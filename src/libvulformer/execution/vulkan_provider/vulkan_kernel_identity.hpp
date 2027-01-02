#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace vulformer {

enum class PhysicalGemmKernelFamily;

enum class VulkanKernelId : std::uint32_t {
  PreparedFloat32Gemm = 1,
  Float32RmsNorm = 2,
  Float32ResidualAdd = 3,
  Float32ElementwiseMultiply = 4,
  Float32SiluMultiply = 5,
  PagedKvPageSummaryFloat32 = 6,
  PagedKvReductionFloat32 = 7,
  Float32SplitHalfRope = 8,
  Float32TokenEmbeddingGather = 9,
  Float32InterleavedRope = 10,
  QuantizedQ5_0Private4 = 11,
  QuantizedQ5_0Private8 = 12,
  QuantizedQ5_0Private16 = 13,
  QuantizedQ5_0Private32 = 14,
  QuantizedQ8_0Private4 = 15,
  QuantizedQ8_0Private8 = 16,
  QuantizedQ8_0Private16 = 17,
  QuantizedQ8_0Private32 = 18,
  QuantizedQ4_KPrivate4 = 19,
  QuantizedQ4_KPrivate8 = 20,
  QuantizedQ4_KPrivate16 = 21,
  QuantizedQ4_KPrivate32 = 22,
  QuantizedQ6_KPrivate4 = 23,
  QuantizedQ6_KPrivate8 = 24,
  QuantizedQ6_KPrivate16 = 25,
  QuantizedQ6_KPrivate32 = 26,
  QuantizedQ8_0EmbeddingGather = 27,
  QuantizedQ5_0EmbeddingGather = 28,
  Float32GeluMultiply = 29,
  Float32UnaryTransform = 30,
  Float32RoutedMoe = 31,
  QuantizedMxfp4Private4 = 32,
  QuantizedMxfp4Private8 = 33,
  QuantizedMxfp4Private16 = 34,
  QuantizedMxfp4Private32 = 35,
  QuantizedQ4_KEmbeddingGather = 36,
  QuantizedQ6_KEmbeddingGather = 37,
  QuantizedF16Private4 = 38,
  QuantizedF16Private8 = 39,
  QuantizedF16Private16 = 40,
  QuantizedF16Private32 = 41,
  QuantizedQ4_0Private4 = 42,
  QuantizedQ4_0Private8 = 43,
  QuantizedQ4_0Private16 = 44,
  QuantizedQ4_0Private32 = 45,
  QuantizedQ5_1Private4 = 46,
  QuantizedQ5_1Private8 = 47,
  QuantizedQ5_1Private16 = 48,
  QuantizedQ5_1Private32 = 49,
  QuantizedF16EmbeddingGather = 50,
  QuantizedQ4_0EmbeddingGather = 51,
  QuantizedQ5_1EmbeddingGather = 52,
  Float32ExpertRouteSelect = 53,
  Float32GptOssSwiGlu = 54,
  Bf16WeightFloat32Gemm = 55,
  Bf16TokenEmbeddingGather = 56,
  QuantizedQ5_KEmbeddingGather = 57,
  QuantizedQ5_0OutputTile4BlockKLocal64 = 58,
  QuantizedQ5_0RowTile1OutputTile4BlockKLocal64 = 59,
  QuantizedQ5_0ScalarRowTile6BlockKLocal32 = 60,
  QuantizedQ5_0ScalarRowTile8BlockKLocal32 = 61,
  QuantizedQ5_0ScalarRowTile8BlockKLocal64 = 62,
  Q8Act1InputConversion = 63,
  QuantizedQ5_0Int8InputDirect = 64,
  QuantizedQ5_0Int8Local64Column2Row8 = 65,
  QuantizedQ5_0Int8Local32Column1Row8 = 66,
  QuantizedQ5_0Int8Local64Column1Row8 = 67,
  QuantizedQ5_0Int8Local32Column2Row4 = 68,
  QuantizedQ5_0Int8Local64Column2Row4 = 69,
  QuantizedQ5_0Int8Local32Column1Row4 = 70,
  QuantizedQ5_0Int8Local64Column1Row4 = 71,
  QuantizedQ8_0Int8InputDirect = 72,
  QuantizedQ4_0Int8InputDirect = 73,
  QuantizedQ5_1Int8InputDirect = 74,
  QuantizedQ6_KInt8InputDirect = 75,
  QuantizedQ4_KInt8InputDirect = 76,
  QuantizedMxfp4Int8InputDirect = 77,
  QuantizedQ5_KPrivate4 = 78,
  QuantizedQ5_KPrivate8 = 79,
  QuantizedQ5_KPrivate16 = 80,
  QuantizedQ5_KPrivate32 = 81,
  QuantizedQ5_KInt8InputDirect = 82,
  CompactMlaPageSummaryFloat32 = 83,
  CompactMlaQueryRopeFloat32 = 84,
  Kvr1_3InputConversion = 85,
  QuantizedQ5_0Int16InputDirect = 86,
  QuantizedQ8_0Int16InputDirect = 87,
  QuantizedQ4_0Int16InputDirect = 88,
  QuantizedQ5_1Int16InputDirect = 89,
  QuantizedQ6_KInt16InputDirect = 90,
  QuantizedQ4_KInt16InputDirect = 91,
  QuantizedQ5_KInt16InputDirect = 92,
  QuantizedMxfp4Int16InputDirect = 93,
  PagedKvFusedPageSummaryFloat32 = 94,
  PagedKvDecodeBlockFloat32 = 95,
  Float32ResidualRmsNorm = 96,
  QuantizedInt16SiluInputConversion = 97,
  PagedKvDecodeCohortFloat32 = 98,
  Float32Argmax = 99,
  PagedKvCompiledDecodeCohortFloat32 = 100,
  Float32CompiledSplitHalfRope = 101,
  Float32CompiledInterleavedRope = 102,
  QuantizedQ5_0Int16CooperativeTile16 = 103,
  QuantizedQ8_0Int16CooperativeTile16 = 104,
  QuantizedQ4_KInt16CooperativeTile16 = 105,
  QuantizedQ6_KInt16CooperativeTile16 = 106,
  QuantizedQ5_0Int16DirectInputCooperativeTile64 = 107,
  QuantizedQ5_0Int16CooperativeTile64 = 108,
  QuantizedQ5_0Int16CooperativeRow24Tile64 = 109,
  PagedKvCompiledDecodeCandidateWriteFloat32 = 110,
  QuantizedQ4_KInt16CooperativeTile64 = 111,
  PagedKvCompiledDecodeCohortCorrectnessFloat32 = 112,
  Float32ExpertContributionMerge = 113,
  Float32ExpertRouteCompact = 114,
  DeviceActiveF16Gemm = 115,
  DeviceActiveQ4_0Gemm = 116,
  DeviceActiveQ5_0Gemm = 117,
  DeviceActiveQ5_1Gemm = 118,
  DeviceActiveQ8_0Gemm = 119,
  DeviceActiveQ4_KGemm = 120,
  DeviceActiveQ5_KGemm = 121,
  DeviceActiveQ6_KGemm = 122,
  DeviceActiveMxfp4Gemm = 123,
  Float32ExpertRouteScatter = 124,
  GroupedExpertF16Gemm = 125,
  GroupedExpertQ4_0Gemm = 126,
  GroupedExpertQ5_0Gemm = 127,
  GroupedExpertQ5_1Gemm = 128,
  GroupedExpertQ8_0Gemm = 129,
  GroupedExpertQ4_KGemm = 130,
  GroupedExpertQ5_KGemm = 131,
  GroupedExpertQ6_KGemm = 132,
  GroupedExpertMxfp4Gemm = 133,
  Float32GroupedGateActivation = 134,
  GroupedExpertQ4_0Int16Gemm = 135,
  GroupedExpertQ5_0Int16Gemm = 136,
  GroupedExpertQ5_1Int16Gemm = 137,
  GroupedExpertQ8_0Int16Gemm = 138,
  GroupedExpertQ4_KInt16Gemm = 139,
  GroupedExpertQ5_KInt16Gemm = 140,
  GroupedExpertQ6_KInt16Gemm = 141,
  GroupedExpertMxfp4Int16Gemm = 142,
  QuantizedQ3_KPrivate4 = 143,
  QuantizedQ3_KPrivate8 = 144,
  QuantizedQ3_KPrivate16 = 145,
  QuantizedQ3_KPrivate32 = 146,
  QuantizedQ3_KEmbeddingGather = 147,
  QuantizedQ3_KInt16InputDirect = 148,
  DeviceActiveQ3_KGemm = 149,
  GroupedExpertQ3_KGemm = 150,
  GroupedExpertQ3_KInt16Gemm = 151,
  QuantizedQ3_KInt8InputDirect = 152,
  ExpertRowMap = 153,
  Float32RowSigmoidMultiply = 154,
  GroupedExpertFloat32Gemm = 155,
  GroupedExpertBf16Gemm = 156,
  QuantizedIQ4_NLPrivate4 = 157,
  QuantizedIQ4_NLPrivate8 = 158,
  QuantizedIQ4_NLPrivate16 = 159,
  QuantizedIQ4_NLPrivate32 = 160,
  QuantizedIQ4_XSPrivate4 = 161,
  QuantizedIQ4_XSPrivate8 = 162,
  QuantizedIQ4_XSPrivate16 = 163,
  QuantizedIQ4_XSPrivate32 = 164,
  QuantizedIQ4_NLEmbeddingGather = 165,
  QuantizedIQ4_XSEmbeddingGather = 166,
  DeviceActiveIQ4_NLGemm = 167,
  DeviceActiveIQ4_XSGemm = 168,
  GroupedExpertIQ4_NLGemm = 169,
  GroupedExpertIQ4_XSGemm = 170,
  CommonFourBitPaletteGemm4 = 171,
  CommonFourBitPaletteGemm32 = 172,
  CommonFourBitPaletteEmbeddingGather = 173,
  GroupedExpertFourBitPaletteGemm = 174,
  PagedKvEncodeBlock = 175,
  PagedKvEncodedPageSummaryFloat32 = 176,
  PagedKvEncodedFusedPageSummaryFloat32 = 177,
  PagedKvEncodedFixedPageSummaryFloat32 = 178,
  PagedKvEncodedFixedFusedPageSummaryFloat32 = 179,
  PagedKvCompiledEncodedDecodeCohortFloat32 = 180,
  PagedKvCompiledEncodedDecodeCohortCorrectnessFloat32 = 181,
  PagedKvCompiledEncodedDecodeCandidateWriteFloat32 = 182,
  QuantizedQ4_KInt16InputRow1 = 183,
  QuantizedQ6_KInt16InputRow1 = 184,
  QuantizedQ5_0Int16InputRow1 = 185,
  QuantizedQ8_0Int16InputRow1 = 186,
  QuantizedQ4_0Int16InputRow1 = 187,
  QuantizedQ5_1Int16InputRow1 = 188,
  QuantizedQ3_KInt16InputRow1 = 189,
  QuantizedQ5_KInt16InputRow1 = 190,
  QuantizedMxfp4Int16InputRow1 = 191,
  QuantizedQ4_KInt16InputRow1Column1 = 192,
  QuantizedQ6_KInt16InputRow1Column1 = 193,
  QuantizedQ4_KInt16InputRow1Local64 = 194,
  QuantizedQ6_KInt16InputRow1Local64 = 195,
  QuantizedQ4_KInt16InputRow1Local128 = 196,
  QuantizedQ6_KInt16InputRow1Local128 = 197,
  PagedKvCompiledEncodedDecodeCohortNv2Q10 = 198,
  PagedKvCompiledEncodedDecodeCohortNv2Q8 = 199,
  PagedKvCompiledEncodedDecodeCohortNv2Q8Split = 200,
  PagedKvCompiledEncodedDecodeCohortNv2Q8SplitReduce = 201,
  PagedKvCompiledEncodedDecodeCohortQ8IntDot = 202,
  PagedKvCompiledEncodedDecodeCohortQ10IntDot = 203,
  PagedKvCompiledEncodedDecodeCohortQ8IntDotSplit = 204,
  PagedKvCompiledEncodedDecodeCohortQ10IntDotSplit = 205,
  PagedKvCompiledEncodedDecodeCohortQ8ScalarTile = 206,
  PagedKvCompiledEncodedDecodeCohortLlamaQ8 = 207,
  PagedKvCompiledEncodedDecodeCohortLlamaQ10 = 208,
  PagedKvCompiledDecodeCohortSplitFloat32 = 209,
  PagedKvCompiledEncodedDecodeCohortSplitFloat32 = 210,
  PagedKvCompiledDecodeCohortSplitReduce = 211,
  IntegerSamplingCdf = 212,
  IntegerSamplingMass = 213,
  IntegerSamplingHistogram = 214,
  IntegerSamplingBinPrefix = 215,
  IntegerSamplingScatter = 216,
  IntegerSamplingNucleus = 217,
  QuantizedQ4_KInt16InputRow16 = 218,
  QuantizedQ6_KInt16InputRow16 = 219,
  QuantizedQ3_KInt16InputRow16 = 220,
  QuantizedQ5_0Int16InputRow16 = 221,
  QuantizedQ5_1Int16InputRow16 = 222,
  QuantizedQ5_KInt16InputRow16 = 223,
  QuantizedQ8_0Int16InputRow16 = 224,
  Float32GatedDeltaGates = 225,
  Float32CausalDepthwiseConv1d = 226,
  Float32GatedDeltaRule = 227,
  QuantizedIQ4_NLInt16InputDirect = 228,
  QuantizedIQ4_XSInt16InputDirect = 229,
  QuantizedIQ4_NLInt16InputRow1 = 230,
  QuantizedIQ4_XSInt16InputRow1 = 231,
  QuantizedIQ4_NLInt16InputRow16 = 232,
  QuantizedIQ4_XSInt16InputRow16 = 233,
  Float32LayerNorm = 234,
  Float32BidirectionalAttention = 235,
  VisionUnpackPatches = 236,
  Gemma4UnifiedVisionPositions = 237,
  ReverseExchange = 238,
  TiledRotation = 239,
  Float32GroupNorm = 240,
  Float32ImageLayout = 241,
  Float32WeightedEmbedding = 242,
  QuantizedQ5_KInt16InputRow1Local128 = 243,
  QuantizedQ4_KInt16InputRow4 = 244,
  QuantizedQ5_KInt16InputRow4 = 245,
  QuantizedQ4_KInt16MatrixTile16x64 = 246,
  QuantizedQ5_KInt16MatrixTile16x64 = 247,
  QuantizedQ4_KInt16MatrixTile16x64Local64 = 248,
  QuantizedQ5_KInt16MatrixTile16x64Local64 = 249,
  QuantizedQ6_KInt16MatrixTile16x64Local64 = 250,
  QuantizedQ4_KInt16RegisterTile32x64 = 251,
  PagedKvCompiledPrefillTiledFloat32 = 252,
  PagedKvCompiledPrefillMatrixFloat32 = 253,
  QuantizedQ4_KInt16RegisterTile64x64 = 254,
  QuantizedQ4_KPrefillMatrixRow128 = 255,
  QuantizedQ4_KPrefillMatrixRow256 = 256,
  QuantizedQ6_KPrefillMatrixRow128 = 257,
  QuantizedQ6_KPrefillMatrixRow256 = 258,
  QuantizedQ6_KInt16RegisterTile64x64 = 259,
  Gemma4MtpCommittedQ10Attention = 260,
  Gemma4MtpCommittedQ10AttentionReduce = 261,
  Float32ParallelResidual = 262,
  Float32Qwen4PoolKeys = 263,
  Float32Qwen4ScoreGroups = 264,
  Uint32Qwen4SelectTokens = 265,
  Float32Qwen4SparseAttention = 266,
  Float32Qwen4IndexerTransform = 267,
  CompressedRelocation = 268,
  RelocationMemmove = 269,
  RelocationChain = 270,
  RelocationBands = 271,
  RelocationWave = 272,
  QuantizedQ5_KInt16RegisterTile32x64 = 273,
  QuantizedQ5_KInt16RegisterTile64x64 = 274,
  QuantizedQ5_KPrefillMatrixRow128 = 275,
  QuantizedQ5_KPrefillMatrixRow256 = 276,
  QuantizedQ4_0Int16RegisterTile32x64 = 277,
  QuantizedQ4_0Int16RegisterTile64x64 = 278,
  QuantizedQ4_0PrefillMatrixRow128 = 279,
  QuantizedQ4_0PrefillMatrixRow256 = 280,
  QuantizedQ8_0Int16RegisterTile32x64 = 281,
  QuantizedQ8_0Int16RegisterTile64x64 = 282,
  QuantizedQ8_0PrefillMatrixRow128 = 283,
  QuantizedQ8_0PrefillMatrixRow256 = 284,
  QuantizedQ5_0Int16RegisterTile32x64 = 285,
  QuantizedQ5_0Int16RegisterTile64x64 = 286,
  QuantizedQ5_0PrefillMatrixRow128 = 287,
  QuantizedQ5_0PrefillMatrixRow256 = 288,
  QuantizedQ5_1Int16RegisterTile32x64 = 289,
  QuantizedQ5_1Int16RegisterTile64x64 = 290,
  QuantizedQ5_1PrefillMatrixRow128 = 291,
  QuantizedQ5_1PrefillMatrixRow256 = 292,
  QuantizedIQ4_NLInt16RegisterTile32x64 = 293,
  QuantizedIQ4_NLInt16RegisterTile64x64 = 294,
  QuantizedIQ4_XSInt16RegisterTile32x64 = 295,
  QuantizedIQ4_XSInt16RegisterTile64x64 = 296,
};

inline constexpr std::size_t kVulkanKernelInventorySize = 296;
static_assert(kVulkanKernelInventorySize ==
              static_cast<std::size_t>(
                  VulkanKernelId::QuantizedIQ4_XSInt16RegisterTile64x64));

bool is_packed_prefill_matrix_kernel(VulkanKernelId id) noexcept;
bool is_int16_register_tile_kernel(VulkanKernelId id) noexcept;

constexpr bool is_ordinary_int16_row1_kernel(VulkanKernelId id) noexcept {
  return (id >= VulkanKernelId::QuantizedQ4_KInt16InputRow1 &&
          id <= VulkanKernelId::QuantizedQ6_KInt16InputRow1Local128) ||
         id == VulkanKernelId::QuantizedQ5_KInt16InputRow1Local128 ||
         id == VulkanKernelId::QuantizedIQ4_NLInt16InputRow1 ||
         id == VulkanKernelId::QuantizedIQ4_XSInt16InputRow1;
}

constexpr bool is_ordinary_int16_row1_column1_kernel(
    VulkanKernelId id) noexcept {
  return id == VulkanKernelId::QuantizedQ4_KInt16InputRow1Column1 ||
         id == VulkanKernelId::QuantizedQ6_KInt16InputRow1Column1;
}

constexpr bool is_ordinary_int16_row1_local64_kernel(
    VulkanKernelId id) noexcept {
  return id == VulkanKernelId::QuantizedQ4_KInt16InputRow1Local64 ||
         id == VulkanKernelId::QuantizedQ6_KInt16InputRow1Local64;
}

constexpr bool is_ordinary_int16_row1_local128_kernel(
    VulkanKernelId id) noexcept {
  return id == VulkanKernelId::QuantizedQ4_KInt16InputRow1Local128 ||
         id == VulkanKernelId::QuantizedQ6_KInt16InputRow1Local128 ||
         id == VulkanKernelId::QuantizedQ5_KInt16InputRow1Local128;
}

// Identifies the compiled Q5_0 converted-input tile family without a second
// selector; other formats retain distinct one-tile identities.
constexpr bool is_q5_0_int8_kernel(VulkanKernelId id) noexcept {
  return id >= VulkanKernelId::QuantizedQ5_0Int8InputDirect &&
         id <= VulkanKernelId::QuantizedQ5_0Int8Local64Column1Row4;
}

// Identifies every packed-weight consumer of the shared converted input.
constexpr bool is_int8_input_kernel(VulkanKernelId id) noexcept {
  return id == VulkanKernelId::QuantizedQ3_KInt8InputDirect ||
         is_q5_0_int8_kernel(id) ||
         id == VulkanKernelId::QuantizedQ8_0Int8InputDirect ||
         id == VulkanKernelId::QuantizedQ4_0Int8InputDirect ||
         id == VulkanKernelId::QuantizedQ5_1Int8InputDirect ||
         id == VulkanKernelId::QuantizedQ6_KInt8InputDirect ||
         id == VulkanKernelId::QuantizedQ4_KInt8InputDirect ||
         id == VulkanKernelId::QuantizedQ5_KInt8InputDirect ||
         id == VulkanKernelId::QuantizedMxfp4Int8InputDirect;
}

constexpr bool is_grouped_int16_kernel(VulkanKernelId id) noexcept {
  return id == VulkanKernelId::GroupedExpertQ3_KInt16Gemm ||
         (id >= VulkanKernelId::GroupedExpertQ4_0Int16Gemm &&
          id <= VulkanKernelId::GroupedExpertMxfp4Int16Gemm);
}

constexpr bool is_ordinary_int16_row4_kernel(VulkanKernelId id) noexcept {
  return id == VulkanKernelId::QuantizedQ4_KInt16InputRow4 ||
         id == VulkanKernelId::QuantizedQ5_KInt16InputRow4;
}

constexpr bool is_int16_matrix_tile_local64_kernel(VulkanKernelId id) noexcept {
  return id == VulkanKernelId::QuantizedQ4_KInt16MatrixTile16x64Local64 ||
         id == VulkanKernelId::QuantizedQ5_KInt16MatrixTile16x64Local64 ||
         id == VulkanKernelId::QuantizedQ6_KInt16MatrixTile16x64Local64;
}

constexpr bool is_int16_matrix_tile_kernel(VulkanKernelId id) noexcept {
  return id == VulkanKernelId::QuantizedQ4_KInt16MatrixTile16x64 ||
         id == VulkanKernelId::QuantizedQ5_KInt16MatrixTile16x64 ||
         is_int16_matrix_tile_local64_kernel(id);
}

// Identifies the register row-16 tile without changing logical cohort M.
constexpr bool is_ordinary_int16_row16_kernel(VulkanKernelId id) noexcept {
  return id == VulkanKernelId::QuantizedQ4_KInt16InputRow16 ||
         id == VulkanKernelId::QuantizedQ6_KInt16InputRow16 ||
         id == VulkanKernelId::QuantizedQ3_KInt16InputRow16 ||
         id == VulkanKernelId::QuantizedQ5_0Int16InputRow16 ||
         id == VulkanKernelId::QuantizedQ5_1Int16InputRow16 ||
         id == VulkanKernelId::QuantizedQ5_KInt16InputRow16 ||
         id == VulkanKernelId::QuantizedQ8_0Int16InputRow16 ||
         id == VulkanKernelId::QuantizedIQ4_NLInt16InputRow16 ||
         id == VulkanKernelId::QuantizedIQ4_XSInt16InputRow16;
}

// Identifies every packed-weight consumer of the shared block-32,
// two-component activation representation.
inline bool is_int16_input_kernel(VulkanKernelId id) noexcept {
  return id == VulkanKernelId::QuantizedQ3_KInt16InputDirect ||
         id == VulkanKernelId::QuantizedIQ4_NLInt16InputDirect ||
         id == VulkanKernelId::QuantizedIQ4_XSInt16InputDirect ||
         is_ordinary_int16_row1_kernel(id) ||
         is_ordinary_int16_row4_kernel(id) || is_int16_matrix_tile_kernel(id) ||
         is_int16_register_tile_kernel(id) ||
         is_ordinary_int16_row16_kernel(id) || is_grouped_int16_kernel(id) ||
         (id >= VulkanKernelId::QuantizedQ5_0Int16InputDirect &&
          id <= VulkanKernelId::QuantizedMxfp4Int16InputDirect) ||
         id == VulkanKernelId::QuantizedQ5_0Int16CooperativeTile16 ||
         id == VulkanKernelId::QuantizedQ8_0Int16CooperativeTile16 ||
         id == VulkanKernelId::QuantizedQ4_KInt16CooperativeTile16 ||
         id == VulkanKernelId::QuantizedQ6_KInt16CooperativeTile16 ||
         id == VulkanKernelId::QuantizedQ5_0Int16DirectInputCooperativeTile64 ||
         id == VulkanKernelId::QuantizedQ5_0Int16CooperativeTile64 ||
         id == VulkanKernelId::QuantizedQ5_0Int16CooperativeRow24Tile64 ||
         id == VulkanKernelId::QuantizedQ4_KInt16CooperativeTile64;
}

// Identifies the shared large output-tile geometry independently of its
// packed-weight decoder.
constexpr bool is_int16_cooperative_kernel(VulkanKernelId id) noexcept {
  return id == VulkanKernelId::QuantizedQ5_0Int16CooperativeTile16 ||
         id == VulkanKernelId::QuantizedQ8_0Int16CooperativeTile16 ||
         id == VulkanKernelId::QuantizedQ4_KInt16CooperativeTile16 ||
         id == VulkanKernelId::QuantizedQ6_KInt16CooperativeTile16 ||
         id == VulkanKernelId::QuantizedQ5_0Int16CooperativeTile64 ||
         id == VulkanKernelId::QuantizedQ5_0Int16CooperativeRow24Tile64 ||
         id == VulkanKernelId::QuantizedQ4_KInt16CooperativeTile64;
}

// Identifies candidates that create the accepted block-32 activation codes in
// workgroup storage instead of consuming a separately converted scratch bank.
constexpr bool is_int16_direct_input_kernel(VulkanKernelId id) noexcept {
  return id == VulkanKernelId::QuantizedQ5_0Int16DirectInputCooperativeTile64;
}

class VulkanKernelIdentity {
public:
  constexpr VulkanKernelIdentity(VulkanKernelId id, std::uint32_t revision,
                                 std::string_view name) noexcept
      : id_(id), revision_(revision), name_(name) {}
  constexpr VulkanKernelId id() const noexcept { return id_; }
  std::uint32_t revision() const noexcept { return revision_; }
  std::string_view name() const noexcept { return name_; }
  bool operator==(const VulkanKernelIdentity &) const = default;

private:
  VulkanKernelId id_;
  std::uint32_t revision_;
  std::string_view name_;

  friend const VulkanKernelIdentity &vulkan_kernel_identity(VulkanKernelId id);
  friend const std::array<VulkanKernelIdentity, kVulkanKernelInventorySize> &
  vulkan_kernel_inventory() noexcept;
};

const std::array<VulkanKernelIdentity, kVulkanKernelInventorySize> &
vulkan_kernel_inventory() noexcept;
const VulkanKernelIdentity &vulkan_kernel_identity(VulkanKernelId id);
void validate_vulkan_kernel_identity(const VulkanKernelIdentity &identity);
bool is_quantized_vulkan_projection_kernel(VulkanKernelId id) noexcept;
const VulkanKernelIdentity &
vulkan_gemm_kernel_identity(PhysicalGemmKernelFamily family,
                            std::uint64_t physical_revision);

} // namespace vulformer
