#pragma once

#include "kv/cpu_kv_page_manager.hpp"
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace vulformer {

class CpuLayeredKvPageManager {
public:
    CpuLayeredKvPageManager(int n_layers, int total_pages, int tokens_per_page, int kv_dim);
    CpuLayeredKvPageManager(int n_layers, int total_pages,
                            int tokens_per_page, int key_dim, int value_dim);
    // A fixed physical-layer subset occupies compact host storage while
    // callers continue to address layers by their model-wide indices.
    CpuLayeredKvPageManager(
        int n_layers, int total_pages, int tokens_per_page, int key_dim,
        int value_dim, std::span<const int> resident_layers,
        std::optional<KvBlockFormat> block_format = std::nullopt,
        int kv_head_count = 1, bool encoded_key_only = false);
    CpuLayeredKvPageManager(
        int n_layers, int total_pages, int tokens_per_page,
        std::span<const KvLayerByteGeometry> physical_layers,
        std::span<const int> resident_layers,
        std::optional<KvBlockFormat> block_format,
        bool encoded_key_only = false);
    KvPageReservationStatus reserve_initial(RequestId request, int token_capacity);
    KvPageReservationStatus ensure_capacity(RequestId request, int required_logical_tokens,
                                             std::optional<int> committed_tokens = {});
    void release(RequestId request);

    int n_layers() const { return n_layers_; }
    int total_pages() const { return manager_->total_pages(); }
    int free_pages() const { return manager_->free_pages(); }
    int used_pages() const { return manager_->used_pages(); }

    int total_slots() const { return manager_->total_slots(); }
    int free_slots() const { return manager_->free_slots(); }
    int used_slots() const { return manager_->used_slots(); }
    // Forwards the immutable per-slot allocation extent across all layers.
    size_t allocation_bytes_per_slot() const {
      return manager_->allocation_bytes_per_slot();
    }
    int maximum_request_page_count() const {
      return manager_->maximum_request_page_count();
    }
    int maximum_request_token_capacity() const {
      return manager_->maximum_request_token_capacity();
    }

    int tokens_per_page() const { return tokens_per_page_; }
    int kv_dim() const { return key_dim_; }
    int key_dim() const { return key_dim_; }
    int value_dim() const { return value_dim_; }
    int resident_layer_count() const noexcept { return resident_layer_count_; }
    bool owns_layer(int layer) const noexcept;
    std::optional<KvBlockFormat> block_format() const noexcept {
      return block_format_;
    }
    bool encoded_key_only() const noexcept { return encoded_key_only_; }
    const KvOwnerPageRegion &layer_region(int layer) const;
    std::optional<CpuKvTokenRange> layer_token_range(
        RequestId request, int layer, int begin, int count) const;

    int request_page_count(RequestId request) const { return manager_->request_page_count(request); }
    int request_token_capacity(RequestId request) const { return manager_->request_token_capacity(request); }

    std::shared_ptr<CpuKvPageManager> underlying_manager() const { return manager_; }

private:
    int n_layers_;
    int tokens_per_page_;
    int key_dim_;
    int value_dim_;
    std::shared_ptr<CpuKvPageManager> manager_;
    std::vector<int> layer_slots_;
    int resident_layer_count_ = 0;
    KvLayeredPageByteLayout layered_layout_;
    std::optional<KvBlockFormat> block_format_;
    bool encoded_key_only_ = false;
};

// Compact MLA stores one encoded latent K vector and one independent F32
// rotary V vector per token. The manager owns their page extents together.
std::shared_ptr<CpuLayeredKvPageManager>
make_compact_mla_cpu_layered_kv_page_manager(
    int n_layers, int total_pages, int tokens_per_page, int latent_dim,
    int rotary_dim, KvBlockFormat latent_format,
    std::span<const int> resident_layers = {});

} // namespace vulformer
