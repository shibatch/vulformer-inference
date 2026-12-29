#pragma once

#include "kv/kv_block_codec.hpp"
#include <string>
#include <cstdint>
#include <cstddef>
#include <optional>
#include <span>
#include <vector>

namespace vulformer {

// --- KV Element Type ---

enum class KvElementType {
    F32,
    F16,
    BF16,
    Q8,
    Q4,
    Packed,
};

const char* kv_element_type_name(KvElementType type);

// --- KV Quantization Kind ---

enum class KvQuantizationKind {
    None,
    PerPageScale,
    PerEntryScale,
    PerGroupScale,
};

const char* kv_quantization_kind_name(KvQuantizationKind kind);

// --- KV Tensor Layout ---

struct KvTensorLayout {
    KvElementType element_type = KvElementType::F32;
    KvQuantizationKind quantization = KvQuantizationKind::None;

    int entry_capacity = 0;
    int entry_dim = 0;

    int group_size = 0;

    size_t data_bytes_per_page = 0;
    size_t metadata_bytes_per_page = 0;
    size_t alignment = 0;

    // Populated for the canonical block-32 KV formats. Entries are tokens;
    // groups never cross a head or a token boundary. Rotary values, when
    // present for compact MLA, follow the encoded latent payload as F32.
    std::optional<KvBlockFormat> block_format;
    int head_count = 0;
    int head_dim = 0;
    int rotary_dim = 0;
    size_t entry_stride_bytes = 0;

    void validate() const;
};

KvTensorLayout make_f32_kv_tensor_layout(int entry_capacity, int entry_dim);
KvTensorLayout make_f16_kv_tensor_layout(int entry_capacity, int entry_dim);
KvTensorLayout make_block_kv_tensor_layout(KvBlockFormat format,
                                            int entry_capacity, int head_count,
                                            int head_dim, int rotary_dim = 0);

// Physical extent of one K or V token, including each head's encoded tail.
struct KvTokenByteLayout {
    size_t entry_stride_bytes;
    size_t bytes_for_tokens(size_t count) const;
};

KvTokenByteLayout kv_token_byte_layout(int head_count, int head_dim,
                                       int rotary_dim,
                                       std::optional<KvBlockFormat> format);

// Byte counts also locate a token relative to the start of each plane.
struct KvPlaneExtents {
    size_t keys;
    size_t values;
    size_t total_bytes() const;
};

struct KvOwnerTokenLayout {
    KvTokenByteLayout keys;
    KvTokenByteLayout values;
    KvPlaneExtents prefix(size_t tokens) const;
};

// The sole checked authority for logical page payload, aligned physical page
// stride and a growth block's exact last-page extent. CPU page slices and GPU
// capacity/allocation use it; semantic aliases must be counted by their
// physical owner, not by constructing another layout.
struct KvPageByteLayout {
    size_t entry_stride_bytes = 0;
    size_t payload_bytes = 0;
    size_t page_stride_bytes = 0;

    size_t allocation_bytes(size_t page_count) const;
    bool fits_bytes(size_t page_count, size_t byte_capacity) const;
};

KvPageByteLayout kv_page_byte_layout(int tokens_per_page, int head_count,
                                      int head_dim, int rotary_dim,
                                      std::optional<KvBlockFormat> format,
                                      size_t alignment);

// The semantic layer names its physical KV owner. Aliases must have exactly
// the owner's stored shape; query-head geometry is deliberately absent here.
struct KvLayerByteGeometry {
    int storage_layer = -1;
    int kv_head_count = 0;
    int key_head_dim = 0;
    int value_head_dim = 0;
};

struct KvOwnerPageRegion {
    int layer = -1;
    int kv_head_count = 0;
    int key_head_dim = 0;
    int value_head_dim = 0;
    KvPageByteLayout key;
    KvPageByteLayout value;
    size_t key_offset_bytes = 0;
    size_t value_offset_bytes = 0;
};

// One logical page/slot spans all physical owners. K and V have separate
// plane offsets; each owner's per-token stride comes from KvPageByteLayout.
struct KvLayeredPageByteLayout {
    std::vector<KvOwnerPageRegion> owners;
    std::vector<size_t> owner_region_for_layer;
    size_t alignment = 0;
    KvPageByteLayout key_plane;
    KvPageByteLayout value_plane;

    const KvOwnerPageRegion &for_layer(int layer) const;
    size_t allocation_bytes(size_t page_count) const;
    bool fits_bytes(size_t page_count, size_t byte_capacity) const;
};

KvLayeredPageByteLayout kv_layered_page_byte_layout(
    int tokens_per_page, std::span<const KvLayerByteGeometry> layers,
    std::optional<KvBlockFormat> format, bool encoded_key_only,
    size_t alignment);

} // namespace vulformer
