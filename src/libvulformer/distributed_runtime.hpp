#pragma once

#include <string>
#include <vector>
#include <cstdint>
#include <cstddef>
#include <memory>
#include <stdexcept>

namespace vulformer {

// --- Identity Types ---

struct WorkerId {
    std::string value;

    bool operator==(const WorkerId& other) const { return value == other.value; }
    bool operator!=(const WorkerId& other) const { return value != other.value; }
    bool operator<(const WorkerId& other) const { return value < other.value; }

    std::string to_string() const { return "WorkerId(" + value + ")"; }
    void validate() const;
};

struct WorkerSessionId {
    std::string value;

    bool operator==(const WorkerSessionId& other) const { return value == other.value; }
    bool operator!=(const WorkerSessionId& other) const { return value != other.value; }
    bool operator<(const WorkerSessionId& other) const { return value < other.value; }

    std::string to_string() const { return "WorkerSessionId(" + value + ")"; }
    void validate() const;
};

struct RuntimeEpoch {
    uint64_t value = 0;

    bool operator==(const RuntimeEpoch& other) const { return value == other.value; }
    bool operator!=(const RuntimeEpoch& other) const { return value != other.value; }
    bool operator<(const RuntimeEpoch& other) const { return value < other.value; }
    bool operator<=(const RuntimeEpoch& other) const { return value <= other.value; }
    bool operator>(const RuntimeEpoch& other) const { return value > other.value; }
    bool operator>=(const RuntimeEpoch& other) const { return value >= other.value; }

    std::string to_string() const { return "RuntimeEpoch(" + std::to_string(value) + ")"; }
};

// --- Worker Lifecycle ---

enum class WorkerLifecycleState {
    Joining,
    Validating,
    Warming,
    Active,
    Draining,
    Unreachable,
    Removed,
};

const char* worker_lifecycle_state_name(WorkerLifecycleState state);

// --- Distributed Place ---

enum class DistributedPlaceKind {
    Cpu,
    VulkanDevice,
};

const char* distributed_place_kind_name(DistributedPlaceKind kind);

struct DistributedPlace {
    WorkerId worker;
    DistributedPlaceKind kind = DistributedPlaceKind::Cpu;
    int local_index = 0;

    bool operator==(const DistributedPlace& other) const {
        return worker == other.worker && kind == other.kind && local_index == other.local_index;
    }
    bool operator!=(const DistributedPlace& other) const { return !(*this == other); }
    bool operator<(const DistributedPlace& other) const;

    std::string to_string() const;
    void validate() const;
};

// --- Capabilities ---

enum class TaskKind {
    Unknown,
    Gemm,
    ResidentGemm,
    Transfer,
    Elementwise,
    Attention,
    KvCache,
};

const char* task_kind_name(TaskKind kind);

enum class DistributedTensorMemoryKind {
    CpuPageable,
    CpuPinned,
    GpuDeviceLocal,
    GpuHostVisible,
    GpuStaging,
};

const char* distributed_tensor_memory_kind_name(DistributedTensorMemoryKind kind);

enum class QuantizationKind {
    Unknown,
    Fp32,
    Fp16,
    Bf16,
    Int8,
    Q4,
};

const char* quantization_kind_name(QuantizationKind kind);

struct PlaceCapabilities {
    DistributedPlace place;
    std::string device_name;

    std::size_t total_memory_bytes = 0;
    std::size_t recommended_budget_bytes = 0;

    bool supports_fp32 = false;
    bool supports_fp16_storage = false;
    bool supports_fp16_compute = false;
    bool supports_bf16_storage = false;
    bool supports_bf16_compute = false;

    bool supports_int8 = false;
    bool supports_q4_gemm = false;

    bool supports_host_visible_memory = false;
    bool supports_peer_transfer = false;

    std::vector<TaskKind> supported_task_kinds;
    std::vector<DistributedTensorMemoryKind> supported_memory_kinds;
    std::vector<QuantizationKind> supported_quantization_kinds;

    void validate() const;
};

struct WorkerCapabilities {
    WorkerId worker;
    WorkerSessionId session;
    std::string protocol_version;
    std::vector<PlaceCapabilities> places;

    void validate() const;
};

struct WorkerCapabilitiesTable {
    std::vector<WorkerCapabilities> workers;

    void validate() const;
};

// --- Configuration ---

enum class PlaceRole {
    General,
    Attention,
    DenseFfn,
    ExpertFfn,
    KvStaging,
    WeightResident,
};

const char* place_role_name(PlaceRole role);

struct PlaceConfig {
    DistributedPlace place;
    bool enabled = true;
    PlaceRole role = PlaceRole::General;
    std::size_t memory_budget_bytes = 0;

    bool allow_attention = false;
    bool allow_dense_ffn = false;
    bool allow_expert_gemm = false;
    bool allow_kv_staging = false;
    bool allow_weight_residency = false;

    void validate() const;
    void validate_against_capabilities(const PlaceCapabilities& caps) const;
};

struct RuntimeConfig {
    std::vector<PlaceConfig> places;

    void validate() const;
    void validate_against_capabilities(const WorkerCapabilitiesTable& capabilities) const;
};

// --- State Snapshot ---

struct PlaceState {
    DistributedPlace place;
    bool available = true;
    std::size_t used_memory_bytes = 0;

    void validate() const;
};

struct WorkerState {
    WorkerId worker;
    WorkerSessionId session;
    WorkerLifecycleState lifecycle_state = WorkerLifecycleState::Joining;
    std::vector<PlaceState> places;

    void validate() const;
};

struct RuntimeStateSnapshot {
    RuntimeEpoch epoch;
    std::vector<WorkerState> workers;

    void validate() const;
    void validate_against_capabilities(const WorkerCapabilitiesTable& capabilities) const;
};

// --- Planning Context ---

struct RuntimePlanningContext {
    RuntimeEpoch epoch;
    std::shared_ptr<const RuntimeConfig> config;
    std::shared_ptr<const RuntimeStateSnapshot> state;
    std::shared_ptr<const WorkerCapabilitiesTable> capabilities;

    void validate() const;
};

// --- Execution Plan ---

using TaskId = uint64_t;

struct TaskNodeSpec {
    TaskId id = 0;
    TaskKind kind = TaskKind::Gemm;
    DistributedPlace place;
    std::string debug_name;

    void validate() const;
};

// --- Transfer Plan ---

enum class TransferScope {
    Local,
    Remote,
};

const char* transfer_scope_name(TransferScope scope);

TransferScope classify_transfer_scope(
    const DistributedPlace& src,
    const DistributedPlace& dst);

enum class TransferKind {
    Tensor,
    KvPage,
    ExpertActivation,
    ExpertOutput,
    WeightShard,
    RequestState,
};

const char* transfer_kind_name(TransferKind kind);

struct TransferPlan {
    DistributedPlace src_place;
    DistributedPlace dst_place;
    TransferScope scope = TransferScope::Local;
    TransferKind kind = TransferKind::Tensor;
    std::size_t bytes = 0;

    void validate() const;
};

// --- Remote Dependencies ---

struct RemoteDependency {
    TaskId producer_task = 0;
    TaskId consumer_task = 0;

    WorkerId src_worker;
    WorkerSessionId src_session;
    WorkerId dst_worker;
    WorkerSessionId dst_session;

    TransferPlan transfer;

    void validate() const;
};

struct WorkerPlanFragment {
    RuntimeEpoch epoch;
    WorkerId worker;
    WorkerSessionId session;
    std::vector<TaskNodeSpec> local_tasks;

    std::vector<RemoteDependency> remote_inputs;
    std::vector<RemoteDependency> remote_outputs;

    void validate() const;
};

struct ExecutionPlan {
    RuntimeEpoch epoch;
    std::vector<WorkerPlanFragment> worker_fragments;

    void validate() const;
    void validate_against_context(const RuntimePlanningContext& context) const;
};

} // namespace vulformer
