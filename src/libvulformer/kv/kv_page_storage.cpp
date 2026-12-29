#include "kv/kv_page_storage.hpp"
#include "core/checked/checked.hpp"
#include <stdexcept>
#include <string>
#include <limits>

namespace vulformer {

const char* kv_element_type_name(KvElementType type) {
    switch (type) {
        case KvElementType::F32: return "F32";
        case KvElementType::F16: return "F16";
        case KvElementType::BF16: return "BF16";
        case KvElementType::Q8: return "Q8";
        case KvElementType::Q4: return "Q4";
        case KvElementType::Packed: return "Packed";
        default: return "Unknown";
    }
}

const char* kv_quantization_kind_name(KvQuantizationKind kind) {
    switch (kind) {
        case KvQuantizationKind::None: return "None";
        case KvQuantizationKind::PerPageScale: return "PerPageScale";
        case KvQuantizationKind::PerEntryScale: return "PerEntryScale";
        case KvQuantizationKind::PerGroupScale: return "PerGroupScale";
        default: return "Unknown";
    }
}

static bool is_known_kv_element_type(KvElementType type) {
    switch (type) {
        case KvElementType::F32:
        case KvElementType::F16:
        case KvElementType::BF16:
        case KvElementType::Q8:
        case KvElementType::Q4:
        case KvElementType::Packed:
            return true;
        default:
            return false;
    }
}

static KvElementType block_element_type(KvBlockFormat format) {
    switch (format) {
        case KvBlockFormat::Q4_16_F16: return KvElementType::Q4;
        case KvBlockFormat::Q8_32_F32: return KvElementType::Q8;
        case KvBlockFormat::Q10_32_F32: return KvElementType::Packed;
    }
    throw std::invalid_argument("unknown KV block format");
}

static bool is_known_kv_quantization_kind(KvQuantizationKind kind) {
    switch (kind) {
        case KvQuantizationKind::None:
        case KvQuantizationKind::PerPageScale:
        case KvQuantizationKind::PerEntryScale:
        case KvQuantizationKind::PerGroupScale:
            return true;
        default:
            return false;
    }
}

void KvTensorLayout::validate() const {
    if (!is_known_kv_element_type(element_type)) {
        throw std::runtime_error("KvTensorLayout validation failed: unknown element_type");
    }
    if (!is_known_kv_quantization_kind(quantization)) {
        throw std::runtime_error("KvTensorLayout validation failed: unknown quantization");
    }

    if (entry_capacity <= 0) {
        throw std::runtime_error("KvTensorLayout validation failed: entry_capacity must be greater than 0, got " + std::to_string(entry_capacity));
    }
    if (entry_dim <= 0) {
        throw std::runtime_error("KvTensorLayout validation failed: entry_dim must be greater than 0, got " + std::to_string(entry_dim));
    }
    if (data_bytes_per_page == 0) {
        throw std::runtime_error("KvTensorLayout validation failed: data_bytes_per_page must be greater than 0");
    }
    if (alignment == 0) {
        throw std::runtime_error("KvTensorLayout validation failed: alignment must be greater than 0");
    }

    // if quantization == None, group_size must be zero
    if (quantization == KvQuantizationKind::None) {
        if (group_size != 0) {
            throw std::runtime_error("KvTensorLayout validation failed: group_size must be 0 when quantization is None");
        }
        // element_type should be unquantized: F32, F16, or BF16
        if (element_type != KvElementType::F32 &&
            element_type != KvElementType::F16 &&
            element_type != KvElementType::BF16) {
            throw std::runtime_error("KvTensorLayout validation failed: element_type must be unquantized (F32, F16, BF16) when quantization is None");
        }
    } else {
        // quantization is not None
        // group_size == 0 unless quantization == PerGroupScale
        if (quantization != KvQuantizationKind::PerGroupScale && group_size != 0) {
            throw std::runtime_error("KvTensorLayout validation failed: group_size must be 0 unless quantization is PerGroupScale");
        }
        if (quantization == KvQuantizationKind::PerGroupScale && group_size <= 0) {
            throw std::runtime_error("KvTensorLayout validation failed: group_size must be greater than 0 when quantization is PerGroupScale");
        }
    }

    // if element_type is Q8, Q4, or Packed, quantization must not be None
    if ((element_type == KvElementType::Q8 ||
         element_type == KvElementType::Q4 ||
         element_type == KvElementType::Packed) &&
        quantization == KvQuantizationKind::None) {
        throw std::runtime_error("KvTensorLayout validation failed: quantization must not be None for Q8, Q4, or Packed element types");
    }

    // size arithmetic overflow checks (data_bytes_per_page + metadata_bytes_per_page)
    if (!checked::try_add(data_bytes_per_page, metadata_bytes_per_page)) {
        throw std::runtime_error("KvTensorLayout validation failed: byte size arithmetic overflowed");
    }
    if (block_format) {
        if (quantization != KvQuantizationKind::PerGroupScale || group_size != 32 ||
            head_count <= 0 || head_dim <= 0 || rotary_dim < 0 ||
            metadata_bytes_per_page != 0 ||
            element_type != block_element_type(*block_format))
            throw std::runtime_error("KvTensorLayout canonical block geometry is invalid");
        const auto expected = kv_page_byte_layout(entry_capacity, head_count,
                                                  head_dim, rotary_dim,
                                                  block_format, alignment);
        const auto logical = checked::try_multiply(head_count, head_dim);
        const auto dimension = logical
                                   ? checked::try_add(logical.value(), rotary_dim)
                                   : checked::Result<int>::failure();
        if (!dimension || entry_dim != dimension.value() ||
            entry_stride_bytes != expected.entry_stride_bytes ||
            data_bytes_per_page != expected.payload_bytes)
            throw std::runtime_error("KvTensorLayout canonical block byte extent is invalid");
    }
}

static size_t checked_multiply(size_t a, size_t b) {
    const auto result = checked::try_multiply(a, b);
    if (!result) {
        throw std::runtime_error("Checked multiply overflow");
    }
    return result.value();
}

size_t KvTokenByteLayout::bytes_for_tokens(size_t count) const {
    return checked_multiply(count, entry_stride_bytes);
}

size_t KvPlaneExtents::total_bytes() const {
    const auto sum = checked::try_add(keys, values);
    if (!sum)
        throw std::overflow_error("KV plane extent overflows");
    return sum.value();
}

KvPlaneExtents KvOwnerTokenLayout::prefix(size_t tokens) const {
    return {keys.bytes_for_tokens(tokens), values.bytes_for_tokens(tokens)};
}

KvTokenByteLayout kv_token_byte_layout(int head_count, int head_dim,
                                       int rotary_dim,
                                       std::optional<KvBlockFormat> format) {
    if (head_count <= 0 || head_dim <= 0 || rotary_dim < 0)
        throw std::invalid_argument("KV token geometry is invalid");
    size_t head_bytes = 0;
    if (format) {
        const auto groups = checked::try_ceil_div(static_cast<size_t>(head_dim),
                                                   size_t{32});
        if (!groups)
            throw std::overflow_error("KV token group count overflows");
        head_bytes = checked_multiply(groups.value(),
                                      kv_block_payload_bytes(*format));
    } else {
        head_bytes = checked_multiply(static_cast<size_t>(head_dim), sizeof(float));
    }
    const auto latent_bytes = checked_multiply(static_cast<size_t>(head_count), head_bytes);
    const auto rotary_bytes = checked_multiply(static_cast<size_t>(rotary_dim), sizeof(float));
    const auto entry_bytes = checked::try_add(latent_bytes, rotary_bytes);
    if (!entry_bytes)
        throw std::overflow_error("KV token entry stride overflows");
    return {entry_bytes.value()};
}

KvPageByteLayout kv_page_byte_layout(int tokens_per_page, int head_count,
                                      int head_dim, int rotary_dim,
                                      std::optional<KvBlockFormat> format,
                                      size_t alignment) {
    if (tokens_per_page <= 0 || alignment == 0 ||
        (alignment & (alignment - 1)) != 0)
        throw std::invalid_argument("KV page byte geometry is invalid");
    const auto token = kv_token_byte_layout(head_count, head_dim, rotary_dim, format);
    KvPageByteLayout result;
    result.entry_stride_bytes = token.entry_stride_bytes;
    result.payload_bytes = token.bytes_for_tokens(static_cast<size_t>(tokens_per_page));
    const auto stride = checked::try_align_up(result.payload_bytes, alignment);
    if (!stride)
        throw std::overflow_error("KV page physical stride overflows");
    result.page_stride_bytes = stride.value();
    return result;
}

size_t KvPageByteLayout::allocation_bytes(size_t page_count) const {
    if (page_count == 0 || payload_bytes == 0 || page_stride_bytes < payload_bytes)
        throw std::invalid_argument("KV page allocation geometry is invalid");
    const auto prefix = checked::try_multiply(page_count - 1, page_stride_bytes);
    const auto total = prefix ? checked::try_add(prefix.value(), payload_bytes)
                              : checked::Result<size_t>::failure();
    if (!total)
        throw std::overflow_error("KV page allocation extent overflows");
    return total.value();
}

bool KvPageByteLayout::fits_bytes(size_t page_count, size_t byte_capacity) const {
    return allocation_bytes(page_count) <= byte_capacity;
}

const KvOwnerPageRegion &KvLayeredPageByteLayout::for_layer(int layer) const {
    if (layer < 0 || static_cast<size_t>(layer) >= owner_region_for_layer.size())
        throw std::out_of_range("KV layered byte layout layer is invalid");
    return owners.at(owner_region_for_layer[static_cast<size_t>(layer)]);
}

size_t KvLayeredPageByteLayout::allocation_bytes(size_t page_count) const {
    const auto total = checked::try_add(key_plane.allocation_bytes(page_count),
                                        value_plane.allocation_bytes(page_count));
    if (!total)
        throw std::overflow_error("KV layered page allocation extent overflows");
    return total.value();
}

bool KvLayeredPageByteLayout::fits_bytes(size_t page_count,
                                          size_t byte_capacity) const {
    return allocation_bytes(page_count) <= byte_capacity;
}

KvLayeredPageByteLayout kv_layered_page_byte_layout(
    int tokens_per_page, std::span<const KvLayerByteGeometry> layers,
    std::optional<KvBlockFormat> format, bool encoded_key_only,
    size_t alignment) {
    if (layers.empty() ||
        layers.size() > static_cast<size_t>(std::numeric_limits<int>::max()) ||
        (encoded_key_only && !format))
        throw std::invalid_argument("KV layered page geometry is invalid");
    KvLayeredPageByteLayout result;
    result.alignment = alignment;
    result.owner_region_for_layer.reserve(layers.size());
    result.owners.reserve(layers.size());
    for (size_t index = 0; index < layers.size(); ++index) {
        const auto &shape = layers[index];
        const int owner = shape.storage_layer < 0
                              ? static_cast<int>(index) : shape.storage_layer;
        if (shape.storage_layer < -1 || owner < 0 ||
            owner > static_cast<int>(index))
            throw std::invalid_argument("KV layered page owner is invalid");
        if (owner != static_cast<int>(index)) {
            const auto &source = layers[static_cast<size_t>(owner)];
            if ((source.storage_layer >= 0 && source.storage_layer != owner) ||
                shape.kv_head_count != source.kv_head_count ||
                shape.key_head_dim != source.key_head_dim ||
                shape.value_head_dim != source.value_head_dim)
                throw std::invalid_argument("KV layered page shared owner shape differs");
            result.owner_region_for_layer.push_back(
                result.owner_region_for_layer[static_cast<size_t>(owner)]);
            continue;
        }
        KvOwnerPageRegion region;
        region.layer = owner;
        region.kv_head_count = shape.kv_head_count;
        region.key_head_dim = shape.key_head_dim;
        region.value_head_dim = shape.value_head_dim;
        region.key = kv_page_byte_layout(tokens_per_page, shape.kv_head_count,
                                         shape.key_head_dim, 0, format, alignment);
        region.value = kv_page_byte_layout(
            tokens_per_page, shape.kv_head_count, shape.value_head_dim, 0,
            encoded_key_only ? std::nullopt : format, alignment);
        region.key_offset_bytes = result.key_plane.page_stride_bytes;
        region.value_offset_bytes = result.value_plane.page_stride_bytes;
        const auto key_end = checked::try_add(region.key_offset_bytes,
                                               region.key.payload_bytes);
        const auto value_end = checked::try_add(region.value_offset_bytes,
                                                 region.value.payload_bytes);
        const auto key_stride = checked::try_add(region.key_offset_bytes,
                                                  region.key.page_stride_bytes);
        const auto value_stride = checked::try_add(region.value_offset_bytes,
                                                    region.value.page_stride_bytes);
        if (!key_end || !value_end || !key_stride || !value_stride)
            throw std::overflow_error("KV layered page byte extent overflows");
        result.key_plane.payload_bytes = key_end.value();
        result.value_plane.payload_bytes = value_end.value();
        result.key_plane.page_stride_bytes = key_stride.value();
        result.value_plane.page_stride_bytes = value_stride.value();
        result.owner_region_for_layer.push_back(result.owners.size());
        result.owners.push_back(region);
    }
    return result;
}

KvTensorLayout make_block_kv_tensor_layout(KvBlockFormat format,
                                            int entry_capacity, int head_count,
                                            int head_dim, int rotary_dim) {
    const auto bytes = kv_page_byte_layout(entry_capacity, head_count, head_dim,
                                           rotary_dim, format, 64);
    const auto latent_dim = checked::try_multiply(head_count, head_dim);
    const auto total_dim = latent_dim
                               ? checked::try_add(latent_dim.value(), rotary_dim)
                               : checked::Result<int>::failure();
    if (!total_dim)
        throw std::overflow_error("KV page logical dimension overflows");
    KvTensorLayout layout;
    layout.element_type = block_element_type(format);
    layout.quantization = KvQuantizationKind::PerGroupScale;
    layout.entry_capacity = entry_capacity;
    layout.entry_dim = total_dim.value();
    layout.group_size = 32;
    layout.data_bytes_per_page = bytes.payload_bytes;
    layout.metadata_bytes_per_page = 0; // scales are interleaved in the blocks
    layout.alignment = 64;
    layout.block_format = format;
    layout.head_count = head_count;
    layout.head_dim = head_dim;
    layout.rotary_dim = rotary_dim;
    layout.entry_stride_bytes = bytes.entry_stride_bytes;
    layout.validate();
    return layout;
}

KvTensorLayout make_f32_kv_tensor_layout(int entry_capacity, int entry_dim) {
    if (entry_capacity <= 0 || entry_dim <= 0) {
        throw std::runtime_error("make_f32_kv_tensor_layout: capacity and dimension must be positive");
    }

    KvTensorLayout layout;
    layout.element_type = KvElementType::F32;
    layout.quantization = KvQuantizationKind::None;
    layout.entry_capacity = entry_capacity;
    layout.entry_dim = entry_dim;
    layout.group_size = 0;

    const auto bytes = kv_page_byte_layout(entry_capacity, 1, entry_dim, 0,
                                           std::nullopt, 64);
    layout.data_bytes_per_page = bytes.payload_bytes;
    layout.metadata_bytes_per_page = 0;
    layout.alignment = 64;
    layout.entry_stride_bytes = bytes.entry_stride_bytes;

    return layout;
}

KvTensorLayout make_f16_kv_tensor_layout(int entry_capacity, int entry_dim) {
    if (entry_capacity <= 0 || entry_dim <= 0) {
        throw std::runtime_error("make_f16_kv_tensor_layout: capacity and dimension must be positive");
    }

    KvTensorLayout layout;
    layout.element_type = KvElementType::F16;
    layout.quantization = KvQuantizationKind::None;
    layout.entry_capacity = entry_capacity;
    layout.entry_dim = entry_dim;
    layout.group_size = 0;

    size_t count = checked_multiply(static_cast<size_t>(entry_capacity), static_cast<size_t>(entry_dim));
    layout.data_bytes_per_page = checked_multiply(count, 2); // 2 bytes for F16
    layout.metadata_bytes_per_page = 0;
    layout.alignment = 64;
    layout.entry_stride_bytes = checked_multiply(static_cast<size_t>(entry_dim), 2);

    return layout;
}

} // namespace vulformer
