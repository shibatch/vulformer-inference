#pragma once

#include "kv/cpu_layered_kv_page_manager.hpp"
#include "kv/kv_residency_domains.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace vulformer {

struct RequestPagedKvLayerConfig {
  int kv_head_count = 0;
  int key_head_dim = 0;
  int value_head_dim = 0;
  // Selects the physical layer that owns this semantic layer's committed KV;
  // -1 retains the ordinary one-owner-per-layer mapping.
  int storage_layer = -1;

  int key_row_width() const;
  int value_row_width() const;
  void validate() const;
  friend bool operator==(const RequestPagedKvLayerConfig &,
                         const RequestPagedKvLayerConfig &) = default;
};

struct RequestPagedKvConfig {
  RequestId request;
  int layer_count = 0;
  int tokens_per_page = 0;
  int kv_head_count = 0;
  int key_head_dim = 0;
  int value_head_dim = 0;
  KvPageResidencyTier residency = KvPageResidencyTier::Cpu;
  KvPageBackingKind backing = KvPageBackingKind::CpuRam;
  std::vector<RequestPagedKvLayerConfig> layer_geometry;
  // Empty retains the uniform declaration. A populated fixed plan names each
  // physical storage owner once; semantic aliases inherit that owner's tier.
  std::vector<KvPageResidencyTier> physical_layer_residency;
  // One canonical block format for the initial always-compressed request.
  // Empty preserves F32 pages. Later mixed-page policy owns per-page formats.
  std::optional<KvBlockFormat> block_format;
  // Compact MLA keeps its rotary V plane as FP32 while latent K uses the
  // selected block format. Both planes still share one request transaction.
  bool encoded_key_only = false;
  // Immutable after request construction. Fixed CPU owners are absent from
  // adaptive placement decisions; aliases inherit the physical owner's tier.
  int fixed_cpu_layer_begin = 0;
  int fixed_cpu_layer_end = 0;
  void fix_cpu_layer_range(int begin, int end);
  void fix_cpu_layer_prefix(int prefix);
  bool is_fixed_cpu_layer(int index) const;

  // Materializes the uniform declaration once for either physical provider;
  // nonuniform and shared-layer declarations remain unchanged.
  void resolve_layer_geometry();
  void validate() const;
  const RequestPagedKvLayerConfig &layer(int index) const;
  int storage_layer(int index) const;
  KvPageResidencyTier residency_for_layer(int index) const;
  KvPageBackingKind backing_for_layer(int index) const;
  std::optional<KvBlockFormat> value_block_format() const noexcept {
    return encoded_key_only ? std::nullopt : block_format;
  }
  // Derive physical K/V bytes from the same per-layer geometry used by the
  // request. Semantic aliases refer to one owner region and are charged once.
  KvOwnerTokenLayout token_layout(int physical_layer) const;
  KvLayeredPageByteLayout page_byte_layout(size_t alignment = 64) const;
  bool all_physical_layers_gpu() const noexcept;
  // Returns the physical layer extent required by the semantic-to-storage map.
  int physical_layer_count() const;
  friend bool operator==(const RequestPagedKvConfig &,
                         const RequestPagedKvConfig &) = default;
};

enum class KvPublicationSourceDomain {
  HostVisible,
  DeviceOnly,
};

struct RequestPagedKvLayerPublication {
  RequestId request;
  std::uint64_t transaction = 0;
  int layer = -1;
  int logical_token_begin = 0;
  int token_count = 0;
  int kv_head_count = 0;
  int key_head_dim = 0;
  int value_head_dim = 0;
  KvPageResidencyTier residency = KvPageResidencyTier::Cpu;
  KvPageBackingKind backing = KvPageBackingKind::CpuRam;
  KvTensorLayout key_layout;
  KvTensorLayout value_layout;
  KvPublicationSourceDomain source_domain =
      KvPublicationSourceDomain::HostVisible;
  std::span<const float> keys;
  std::span<const float> values;
};

class RequestPagedKvState;
class CpuFloat32PagedCachedAttentionExecutor;
class PreparedCpuFloat32PagedCachedAttention;
class PreparedVulkanKvCandidateWrite;

// Borrowed physical CPU plane views. The reservation retains their storage;
// the request transaction alone authorizes candidate writes and visibility.
struct RequestPagedKvHostRange {
  // Pins relocatable backing while the caller holds these addresses.
  std::shared_ptr<const void> backing;
  float *keys = nullptr;
  float *values = nullptr;
  int key_row_stride = 0;
  int value_row_stride = 0;
  KvTensorLayout key_layout;
  KvTensorLayout value_layout;
  std::byte *key_bytes = nullptr;
  std::byte *value_bytes = nullptr;
  size_t key_entry_stride_bytes = 0;
  size_t value_entry_stride_bytes = 0;
};

// Holds unpublished physical pages until every owner can satisfy one GPU
// horizon, before execution or for an active successor. Destruction without
// commit returns the prepared leases.
class RequestPagedKvActiveGrowthPreparation {
public:
  virtual ~RequestPagedKvActiveGrowthPreparation() = default;
  virtual void commit() noexcept = 0;
};

// Owns logical page reservation and its resident physical capacity while the
// request transaction remains the sole authority for candidate visibility.
// Geometry is immutable. Placement may change only under the request state's
// exclusive planning-boundary borrow, after the physical movement settles.
class RequestPagedKvReservationAuthority {
public:
  virtual ~RequestPagedKvReservationAuthority() = default;
  virtual const RequestPagedKvConfig &config() const noexcept = 0;
  virtual int total_pages() const noexcept = 0;
  virtual KvPageReservationStatus reserve_initial(RequestId request,
                                                  int token_capacity) = 0;
  // Growth may relocate storage. Only the request transaction knows the
  // committed prefix that must survive replacement.
  virtual KvPageReservationStatus ensure_capacity(RequestId request,
                                                  int logical_tokens, int committed_tokens) = 0;
  // True only when appending future physical pages leaves every already
  // authorized GPU page view and submitted descriptor binding intact.
  virtual bool permits_active_gpu_growth() const noexcept { return false; }
  // Prepare all physical claims before publishing any owner's future horizon.
  // A composite drops every preparation if one device cannot supply pages.
  // Optional refusal detail describes that actual claim, without another probe.
  virtual std::unique_ptr<RequestPagedKvActiveGrowthPreparation>
  prepare_active_gpu_growth(RequestId, int,
                            KvPageReservationStatus * = nullptr) { return {}; }
  virtual void release(RequestId request) = 0;
  virtual int request_page_count(RequestId request) const = 0;
  virtual int request_token_capacity(RequestId request) const = 0;
  virtual std::shared_ptr<RequestPagedKvReservationAuthority>
  physical_backend(int) const noexcept {
    return {};
  }
  virtual bool has_host_storage(int layer) const noexcept { return false; }
  virtual int immutable_host_prefix_tokens() const noexcept { return 0; }
  // Borrow one physical plane pair beginning at the logical token coordinate.
  virtual std::optional<RequestPagedKvHostRange>
  host_token_range(int, int, int) const { return std::nullopt; }
  // A composite request authority may retain a backend reservation without
  // transferring the request transaction to that backend.
  virtual bool binds_backend(
      const RequestPagedKvReservationAuthority &backend) const noexcept {
    return this == &backend;
  }
  virtual void note_physical_residency(int, KvPageResidencyTier) noexcept {}
  // Observability only. The request transaction keeps commit authority.
  virtual void note_committed_tokens(int) noexcept {}
};

struct HostKvTokenRangeView {
  int logical_token_begin = 0;
  int token_count = 0;
  const float *keys = nullptr;
  const float *values = nullptr;
  int key_row_stride = 0;
  int value_row_stride = 0;
  const std::byte *key_bytes = nullptr;
  const std::byte *value_bytes = nullptr;
  size_t key_entry_stride_bytes = 0;
  size_t value_entry_stride_bytes = 0;
  KvTensorLayout key_layout;
  KvTensorLayout value_layout;
};

// An immutable view of a settled host layer. A shared history can place its
// prefix and suffix in separate roots. The coordinator retains the request
// phase while this view is in use.
struct RequestPagedKvCommittedHostView {
  std::array<std::shared_ptr<const void>, 2> owners;
  std::array<HostKvTokenRangeView, 2> storage;
  std::size_t size = 0;
  std::span<const HostKvTokenRangeView> ranges() const noexcept {
    return std::span(storage).first(size);
  }
};

class RequestPagedKvLayerAuthorization {
public:
  struct Core;
  RequestPagedKvLayerAuthorization() noexcept = default;
  RequestPagedKvLayerAuthorization(const RequestPagedKvLayerAuthorization &) =
      delete;
  RequestPagedKvLayerAuthorization &
  operator=(const RequestPagedKvLayerAuthorization &) = delete;
  RequestPagedKvLayerAuthorization(
      RequestPagedKvLayerAuthorization &&) noexcept = default;
  RequestPagedKvLayerAuthorization &
  operator=(RequestPagedKvLayerAuthorization &&) noexcept = default;
  bool active() const noexcept;
  bool prepared() const noexcept;
  // An active successor may be prepared before its predecessor publishes this
  // layer. Execution still requires active().
  bool live_for_preparation() const noexcept;
  RequestId request() const noexcept;
  RequestId execution_request() const noexcept;
  std::uint64_t transaction() const noexcept;
  int layer() const noexcept;
  int candidate_begin() const noexcept;
  int candidate_end() const noexcept;
  const RequestPagedKvConfig &config() const;
  const RequestPagedKvLayerConfig &layer_config() const;
  bool candidate_is_page_resident() const;
  bool reads_prefix_only() const noexcept;
  // Reports only this transaction's settled physical/semantic candidate,
  // never committed visibility from an earlier step.
  bool candidate_published() const noexcept;
  // Binds a physical writer to the reservation owned by this exact request,
  // rather than another reservation with coincidentally equal configuration.
  bool binds_reservation(
      const RequestPagedKvReservationAuthority &reservation) const noexcept;
  // Physical planning borrows the exact capacity owner, without another
  // transaction/publication handle or ownership of logical request pages.
  std::shared_ptr<const RequestPagedKvReservationAuthority>
  reservation_authority() const noexcept;

private:
  friend class RequestPagedKvState;
  friend class RequestPagedKvStepTransaction;
  friend class PreparedCpuFloat32PagedCachedAttention;
  friend class CpuFloat32PagedCachedAttentionExecutor;
  friend class PagedCachedAttentionAuthorityAccess;
  friend class PreparedVulkanKvCandidateWrite;
  friend class RequestPagedKvLayerGrants;
  friend class RequestPagedKvCompiledStepPublication;
  explicit RequestPagedKvLayerAuthorization(std::shared_ptr<Core> core);
  std::span<const HostKvTokenRangeView> host_token_ranges() const;
  std::shared_ptr<void> retained_owner() const;
  void publish_prevalidated(std::span<const float> keys,
                            std::span<const float> values) const noexcept;
  // A settled device copy publishes its physical layer; each semantic alias
  // publishes separately after that owner. Only the Vulkan writer invokes it.
  void publish_device_prevalidated() const noexcept;
  std::shared_ptr<Core> core_;
  std::shared_ptr<const void> host_backing_;
  std::shared_ptr<const void> immutable_host_backing_;
};

// Transfers two handles to one prepared layer transaction exactly once. The
// candidate writer publishes visibility before the attention reader consumes
// it; neither handle creates a second request or reservation authority.
class RequestPagedKvLayerGrants final {
public:
  RequestPagedKvLayerGrants(
      RequestPagedKvLayerAuthorization candidate,
      RequestPagedKvLayerAuthorization attention,
      const RequestPagedKvReservationAuthority &reservation);

  std::pair<RequestPagedKvLayerAuthorization, RequestPagedKvLayerAuthorization>
  take(const char *consumer = "direct");
  // Frozen identity remains available after the one-shot handles move to
  // physical preparation; it cannot mint another publication authority.
  RequestId request() const noexcept { return request_; }
  RequestId execution_request() const noexcept { return execution_request_; }
  std::uint64_t transaction() const noexcept { return transaction_; }
  int layer() const noexcept { return layer_; }
  int candidate_begin() const noexcept { return candidate_begin_; }
  int candidate_end() const noexcept { return candidate_end_; }

private:
  RequestId request_;
  RequestId execution_request_;
  std::uint64_t transaction_ = 0;
  int layer_ = -1;
  int candidate_begin_ = 0;
  int candidate_end_ = 0;
  std::mutex mutex_;
  std::optional<RequestPagedKvLayerAuthorization> candidate_;
  std::optional<RequestPagedKvLayerAuthorization> attention_;
  const char *first_consumer_ = nullptr;
};

// Retains compiled GPU decode candidate and reader grants after physical
// command preparation has moved to the cohort-lifetime program. A complete
// program publishes the entire step; a device-local program publishes only
// its contiguous layer interval after the covering fence. Abandoning either
// value leaves the covered transaction layers unpublished.
class RequestPagedKvCompiledStepPublication final {
public:
  RequestPagedKvCompiledStepPublication() noexcept = default;
  RequestPagedKvCompiledStepPublication(
      const RequestPagedKvCompiledStepPublication &) = delete;
  RequestPagedKvCompiledStepPublication &
  operator=(const RequestPagedKvCompiledStepPublication &) = delete;
  RequestPagedKvCompiledStepPublication(
      RequestPagedKvCompiledStepPublication &&) noexcept = default;
  RequestPagedKvCompiledStepPublication &
  operator=(RequestPagedKvCompiledStepPublication &&) noexcept = default;

  explicit operator bool() const noexcept;
  RequestId request() const noexcept;
  RequestId execution_request() const noexcept;
  std::uint64_t transaction() const noexcept;
  int candidate_begin() const noexcept;
  int candidate_end() const noexcept;
  // Consumes layers in semantic order. Once the first layer is accepted, any
  // identity failure is an internal compiled-program bug and cannot fall back
  // without attempting to reuse one-shot authorities.
  void append_layer(const std::shared_ptr<RequestPagedKvLayerGrants> &grants,
                    const RequestPagedKvReservationAuthority &reservation,
                    int expected_layer) noexcept;
  void seal(int expected_layers) noexcept;
  // A device-local retained command covers only this semantic layer interval.
  // Publication after its fence must not make other devices' KV visible.
  void seal_interval(int first_layer, int end_layer) noexcept;
  void publish_after_device_completion() noexcept;

private:
  friend class RequestPagedKvState;
  std::shared_ptr<void> owner_;
  RequestId request_{};
  std::uint64_t transaction_ = 0;
  int candidate_begin_ = 0;
  int candidate_end_ = 0;
  int first_layer_ = 0;
  int consumed_layers_ = 0;
  bool sealed_ = false;
  bool complete_step_ = false;
  RequestPagedKvCompiledStepPublication(
      std::shared_ptr<void> owner, RequestId request,
      std::uint64_t transaction, int candidate_begin,
      int candidate_end, int layer_count) noexcept;
};

class RequestPagedKvStepTransaction {
public:
  struct Core;
  RequestPagedKvStepTransaction() noexcept = default;
  RequestPagedKvStepTransaction(const RequestPagedKvStepTransaction &) = delete;
  RequestPagedKvStepTransaction &
  operator=(const RequestPagedKvStepTransaction &) = delete;
  RequestPagedKvStepTransaction(RequestPagedKvStepTransaction &&other) noexcept;
  RequestPagedKvStepTransaction &
  operator=(RequestPagedKvStepTransaction &&other) noexcept;
  ~RequestPagedKvStepTransaction();

  bool active() const noexcept;
  std::uint64_t id() const;
  int logical_token_begin() const;
  int logical_token_end() const;
  RequestPagedKvLayerAuthorization authorize_layer(int layer) const;
  void validate_commit_preflight() const;
  void publish_layer(const RequestPagedKvLayerPublication &publication);
  void commit();
  void commit_prevalidated() noexcept;
  // Publish only the accepted part of a settled verification append. No
  // successor may already depend on the rejected suffix.
  void commit_verified_prefix(int accepted_tokens) noexcept;
  // The service has retired all readers and has handed off no layer of
  // this append. Preserve the committed prefix and its reservation.
  void withdraw_unsubmitted() noexcept;

private:
  friend class RequestPagedKvState;
  friend class RequestPagedKvCompiledStepPublication;
  RequestPagedKvStepTransaction(std::shared_ptr<Core> core,
                                std::uint64_t transaction) noexcept;
  void require_active() const;
  void commit_settled(std::optional<int> accepted_tokens) noexcept;
  std::shared_ptr<Core> core_;
  std::uint64_t transaction_ = 0;
};

class RequestPagedKvState {
public:
  class PlacementBoundary final {
  public:
    PlacementBoundary() noexcept = default;
    PlacementBoundary(const PlacementBoundary &) = delete;
    PlacementBoundary &operator=(const PlacementBoundary &) = delete;
    PlacementBoundary(PlacementBoundary &&) noexcept;
    PlacementBoundary &operator=(PlacementBoundary &&) noexcept;
    ~PlacementBoundary();
    explicit operator bool() const noexcept;
    bool
    binds(const RequestPagedKvReservationAuthority &reservation) const noexcept;
    // Physical address maintenance may name a backend of fixed mixed KV.
    // Residency transitions still require the exact canonical reservation.
    bool binds_backend(
        const RequestPagedKvReservationAuthority &reservation) const noexcept;
    int committed_tokens() const;
    // Admission owns the sole quiescent child before scheduler publication.
    // A divergent retained suffix remains physically reserved, but is no
    // longer readable and will be overwritten by subsequent token steps.
    void publish_reused_prefix(int prefix_tokens) const;
    // The batch has already validated its new execution identity. This exact
    // stopped borrow publishes it without acquiring a second placement borrow.
    void publish_execution_request(RequestId request) const noexcept;
    void publish_physical_residency(
        const RequestPagedKvReservationAuthority &backend, int layer,
        KvPageResidencyTier tier) const noexcept;

  private:
    explicit PlacementBoundary(
        std::shared_ptr<RequestPagedKvStepTransaction::Core> core) noexcept;
    void release() noexcept;
    std::shared_ptr<RequestPagedKvStepTransaction::Core> core_;
    friend class RequestPagedKvState;
  };

  // Coordinator-owned request access excludes parallel callers. This borrow
  // additionally excludes prepared/active candidates and externally retained
  // semantic grants or plans, then blocks preparation through settlement.
  PlacementBoundary try_borrow_placement();
  // Snapshot the exact blockers under the transaction owner lock. Diagnostic
  // consumers must not infer quiescence or change ownership from this string.
  std::string placement_diagnostics() const;
  RequestPagedKvState(std::shared_ptr<CpuLayeredKvPageManager> manager,
                      RequestPagedKvConfig config);
  // A non-CPU backing uses the same logical transaction and supplies its own
  // resident page reservation; it cannot access the CPU-only page views.
  RequestPagedKvState(
      std::shared_ptr<RequestPagedKvReservationAuthority> reservation,
      RequestPagedKvConfig config);
  // Fixed mixed placement retains one logical transaction while CPU and GPU
  // providers own only their selected physical layers.
  RequestPagedKvState(
      std::shared_ptr<CpuLayeredKvPageManager> cpu_manager,
      std::shared_ptr<RequestPagedKvReservationAuthority> gpu_reservation,
      RequestPagedKvConfig config);
  // One logical request transaction may bind disjoint physical layer owners
  // on separate devices. owner_by_physical_layer indexes reservations; the
  // first reservation retains the canonical logical page table.
  RequestPagedKvState(
      std::vector<std::shared_ptr<RequestPagedKvReservationAuthority>>
          reservations,
      std::vector<std::size_t> owner_by_physical_layer,
      RequestPagedKvConfig config);
  // A local multi-GPU request may additionally own CPU-resident layers. The
  // CPU owner follows the GPU owners in owner_by_physical_layer.
  RequestPagedKvState(
      std::vector<std::shared_ptr<RequestPagedKvReservationAuthority>>
          gpu_reservations,
      std::shared_ptr<CpuLayeredKvPageManager> cpu_manager,
      std::vector<std::size_t> owner_by_physical_layer,
      RequestPagedKvConfig config);
  RequestPagedKvState(const RequestPagedKvState &) = delete;
  RequestPagedKvState &operator=(const RequestPagedKvState &) = delete;
  RequestPagedKvState(RequestPagedKvState &&) noexcept = default;
  RequestPagedKvState &operator=(RequestPagedKvState &&) noexcept = default;

  const RequestPagedKvConfig &config() const;
  // Stable physical identity stays in config(); a settled continuation binds
  // fresh execution authority without renaming its retained physical pages.
  RequestId execution_request() const;
  void rebind_execution(RequestId request);
  // Checks the exact physical reservation owner before a backend-specific
  // step plan can borrow this request's prepared layer authorizations.
  bool binds_reservation(
      const RequestPagedKvReservationAuthority &reservation) const noexcept;
  // Pins the physical owner for provider lowering. This const view neither
  // retains logical request pages nor grants transaction/publication authority.
  // A moved-from state has no associated reservation.
  std::shared_ptr<const RequestPagedKvReservationAuthority>
  reservation_authority() const noexcept;
  std::shared_ptr<RequestPagedKvReservationAuthority>
  physical_reservation(int layer) const;
  std::shared_ptr<CpuKvPageManager> underlying_page_manager() const;
  int committed_tokens() const;
  // Populate a fresh CPU reservation from an immutable history lease before
  // either the child prompt offset or scheduler work becomes visible.
  std::size_t copy_committed_host_prefix(const RequestPagedKvState &source,
                                         int tokens);
  // Borrow an immutable CPU prefix. The coordinator reserves only the private
  // suffix and the retained reader keeps the source live through execution.
  void share_committed_host_prefix(const RequestPagedKvState &source,
                                   int tokens, std::shared_ptr<const void> reader);
  int immutable_host_prefix_tokens() const noexcept;
  // Admission calls this after the copy batch has completed into the
  // initially private device storage.
  void publish_copied_device_prefix(int tokens);
  // Changes after each published physical layer move. Ahead work may retain
  // host bindings only while this request's placement remains unchanged.
  std::uint64_t placement_generation() const noexcept;
  // Capacity visible to execution across all of the request's physical owners.
  int reserved_token_capacity() const;
  int reserved_page_count() const;
  // Reserve request-owned page storage before the request becomes executable.
  KvPageReservationStatus reserve_token_capacity(int token_capacity);
  // Prepare optional physical GPU runway at an unstarted coordinator entrance,
  // without logical-page publication. Keep that entrance unchanged through
  // immediate commit/abandonment; other required claims may be funded first.
  // Busy/pressure returns null and preserves ordinary per-chunk growth.
  std::unique_ptr<RequestPagedKvActiveGrowthPreparation>
  try_prepare_gpu_token_horizon(int token_capacity);
  std::optional<KvPageReservationStatus>
  try_reserve_active_successor_token_capacity(int token_capacity);
  // Admission sizes the append ring to the request's GPU pipeline before
  // any grant or transaction. The default supports a head and one successor.
  void reserve_live_steps(std::size_t depth);
  bool has_active_transaction() const;
  bool has_prepared_step() const;
  // A bounded prefill wavefront appends one prepared step at a time after
  // the active tail. A predecessor can commit between prepare and begin.
  // The progress lock preserves the prepared tail slot across that commit.
  int layer_readable_tokens(int layer) const;
  int successor_begin_tokens() const;
  bool discarded() const noexcept;
  void discard();
  void prepare_step(int token_count);
  void prepare_successor_step(int token_count);
  void abandon_prepared_successor_step() noexcept;
  // A retained decode owner calls this only after the preceding
  // step has fully settled and released every layer grant. It reuses the
  // request-owned authorization/page-view storage when no external handle is
  // live; ordinary preparation retains prepare_step().
  void prepare_reusable_decode_step(int token_count);
  // Starts the request's existing transaction without constructing semantic
  // layer grants. The returned publication covers every layer but becomes
  // commit-visible only after the compiled GPU program reports completion.
  std::pair<RequestPagedKvStepTransaction,
            RequestPagedKvCompiledStepPublication>
  begin_compiled_gpu_decode_step(int token_count);
  RequestPagedKvLayerAuthorization authorize_prepared_layer(int layer) const;
  RequestPagedKvStepTransaction begin_step(int token_count);
  // Borrows only committed prefix pages. Canvas K/V lives in layer scratch
  // and must never enter the append transaction's publication path.
  RequestPagedKvStepTransaction begin_read_only_canvas_step(int token_count);
  RequestPagedKvStepTransaction begin_successor_step(int token_count);
  RequestPagedKvCommittedHostView
  borrow_committed_host_layer(int layer, int first_token, int end_token) const;
  float committed_key(int layer, int token, int head, int vector) const;
  float committed_value(int layer, int token, int head, int vector) const;

private:
  RequestPagedKvState(
      std::shared_ptr<RequestPagedKvReservationAuthority> reservation,
      std::shared_ptr<CpuLayeredKvPageManager> cpu_manager,
      RequestPagedKvConfig config);
  void prepare_step_impl(int token_count, bool reuse_authorization_storage,
                         bool successor = false, bool read_only_canvas = false);
  RequestPagedKvStepTransaction begin_step_impl(int token_count,
                                                bool planned_successor,
                                                bool read_only_canvas = false);
  std::shared_ptr<RequestPagedKvStepTransaction::Core> core_;
};

} // namespace vulformer
