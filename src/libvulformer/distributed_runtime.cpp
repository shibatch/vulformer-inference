#include "distributed_runtime.hpp"
#include <sstream>
#include <set>

namespace vulformer {

// --- Identity Types ---

void WorkerId::validate() const {
    if (value.empty()) {
        throw std::runtime_error("WorkerId cannot be empty");
    }
}

void WorkerSessionId::validate() const {
    if (value.empty()) {
        throw std::runtime_error("WorkerSessionId cannot be empty");
    }
}

// --- Worker Lifecycle ---

const char* worker_lifecycle_state_name(WorkerLifecycleState state) {
    switch (state) {
        case WorkerLifecycleState::Joining: return "Joining";
        case WorkerLifecycleState::Validating: return "Validating";
        case WorkerLifecycleState::Warming: return "Warming";
        case WorkerLifecycleState::Active: return "Active";
        case WorkerLifecycleState::Draining: return "Draining";
        case WorkerLifecycleState::Unreachable: return "Unreachable";
        case WorkerLifecycleState::Removed: return "Removed";
    }
    return "Unknown";
}

// --- Distributed Place ---

const char* distributed_place_kind_name(DistributedPlaceKind kind) {
    switch (kind) {
        case DistributedPlaceKind::Cpu: return "Cpu";
        case DistributedPlaceKind::VulkanDevice: return "VulkanDevice";
    }
    return "Unknown";
}

bool DistributedPlace::operator<(const DistributedPlace& other) const {
    if (worker != other.worker) {
        return worker < other.worker;
    }
    if (kind != other.kind) {
        return kind < other.kind;
    }
    return local_index < other.local_index;
}

std::string DistributedPlace::to_string() const {
    std::ostringstream oss;
    oss << "DistributedPlace(worker=" << worker.value
        << ", kind=" << distributed_place_kind_name(kind)
        << ", local_index=" << local_index << ")";
    return oss.str();
}

void DistributedPlace::validate() const {
    worker.validate();
    if (local_index < 0) {
        throw std::runtime_error("DistributedPlace local_index cannot be negative");
    }
}

// --- Capabilities ---

const char* task_kind_name(TaskKind kind) {
    switch (kind) {
        case TaskKind::Unknown: return "Unknown";
        case TaskKind::Gemm: return "Gemm";
        case TaskKind::ResidentGemm: return "ResidentGemm";
        case TaskKind::Transfer: return "Transfer";
        case TaskKind::Elementwise: return "Elementwise";
        case TaskKind::Attention: return "Attention";
        case TaskKind::KvCache: return "KvCache";
    }
    return "Unknown";
}

const char* distributed_tensor_memory_kind_name(DistributedTensorMemoryKind kind) {
    switch (kind) {
        case DistributedTensorMemoryKind::CpuPageable: return "CpuPageable";
        case DistributedTensorMemoryKind::CpuPinned: return "CpuPinned";
        case DistributedTensorMemoryKind::GpuDeviceLocal: return "GpuDeviceLocal";
        case DistributedTensorMemoryKind::GpuHostVisible: return "GpuHostVisible";
        case DistributedTensorMemoryKind::GpuStaging: return "GpuStaging";
    }
    return "Unknown";
}

const char* quantization_kind_name(QuantizationKind kind) {
    switch (kind) {
        case QuantizationKind::Unknown: return "Unknown";
        case QuantizationKind::Fp32: return "Fp32";
        case QuantizationKind::Fp16: return "Fp16";
        case QuantizationKind::Bf16: return "Bf16";
        case QuantizationKind::Int8: return "Int8";
        case QuantizationKind::Q4: return "Q4";
    }
    return "Unknown";
}

void PlaceCapabilities::validate() const {
    place.validate();
    for (auto k : supported_task_kinds) {
        if (k == TaskKind::Unknown) {
            throw std::runtime_error("TaskKind::Unknown is not allowed in PlaceCapabilities");
        }
    }
    for (auto q : supported_quantization_kinds) {
        if (q == QuantizationKind::Unknown) {
            throw std::runtime_error("QuantizationKind::Unknown is not allowed in PlaceCapabilities");
        }
    }
}

void RuntimeConfig::validate_against_capabilities(const WorkerCapabilitiesTable& capabilities) const {
    validate();
    for (const auto& pc : places) {
        bool found = false;
        for (const auto& w : capabilities.workers) {
            if (w.worker == pc.place.worker) {
                for (const auto& p : w.places) {
                    if (p.place == pc.place) {
                        pc.validate_against_capabilities(p);
                        found = true;
                        break;
                    }
                }
            }
            if (found) break;
        }
        if (!found) {
            throw std::runtime_error("Place not found in capabilities: " + pc.place.to_string());
        }
    }
}

void WorkerCapabilities::validate() const {
    worker.validate();
    session.validate();
    if (protocol_version.empty()) {
        throw std::runtime_error("WorkerCapabilities protocol_version cannot be empty");
    }
    std::set<DistributedPlace> seen_places;
    for (const auto& p : places) {
        p.validate();
        if (p.place.worker != worker) {
            throw std::runtime_error("PlaceCapabilities worker mismatch in WorkerCapabilities");
        }
        if (!seen_places.insert(p.place).second) {
            throw std::runtime_error("Duplicate place in WorkerCapabilities: " + p.place.to_string());
        }
    }
}

void RuntimeStateSnapshot::validate_against_capabilities(const WorkerCapabilitiesTable& capabilities) const {
    validate();
    for (const auto& ws : workers) {
        bool worker_found = false;
        for (const auto& w : capabilities.workers) {
            if (w.worker == ws.worker) {
                if (w.session != ws.session) {
                    throw std::runtime_error("Worker session mismatch: " + ws.worker.to_string());
                }
                for (const auto& ps : ws.places) {
                    bool place_found = false;
                    for (const auto& p : w.places) {
                        if (p.place == ps.place) {
                            if (ps.used_memory_bytes > p.total_memory_bytes) {
                                throw std::runtime_error("used_memory_bytes exceeds total_memory_bytes for " + ps.place.to_string());
                            }
                            place_found = true;
                            break;
                        }
                    }
                    if (!place_found) {
                        throw std::runtime_error("Place state not found in capabilities: " + ps.place.to_string());
                    }
                }
                worker_found = true;
                break;
            }
        }
        if (!worker_found) {
            throw std::runtime_error("Worker state not found in capabilities: " + ws.worker.to_string());
        }
    }
}

void WorkerCapabilitiesTable::validate() const {
    std::set<WorkerId> seen_workers;
    std::set<WorkerSessionId> seen_sessions;
    for (const auto& w : workers) {
        w.validate();
        if (!seen_workers.insert(w.worker).second) {
            throw std::runtime_error("Duplicate worker in WorkerCapabilitiesTable: " + w.worker.to_string());
        }
        if (!seen_sessions.insert(w.session).second) {
            throw std::runtime_error("Duplicate session in WorkerCapabilitiesTable: " + w.session.to_string());
        }
    }
}

// --- Configuration ---

const char* place_role_name(PlaceRole role) {
    switch (role) {
        case PlaceRole::General: return "General";
        case PlaceRole::Attention: return "Attention";
        case PlaceRole::DenseFfn: return "DenseFfn";
        case PlaceRole::ExpertFfn: return "ExpertFfn";
        case PlaceRole::KvStaging: return "KvStaging";
        case PlaceRole::WeightResident: return "WeightResident";
    }
    return "Unknown";
}

void PlaceConfig::validate() const {
    place.validate();
}

void PlaceConfig::validate_against_capabilities(const PlaceCapabilities& caps) const {
    if (place != caps.place) {
        throw std::runtime_error("Place mismatch during PlaceConfig capability validation");
    }
    if (memory_budget_bytes > caps.total_memory_bytes) {
        throw std::runtime_error("PlaceConfig memory_budget_bytes exceeds total_memory_bytes capability");
    }
}

void RuntimeConfig::validate() const {
    std::set<DistributedPlace> seen_places;
    for (const auto& p : places) {
        p.validate();
        if (!seen_places.insert(p.place).second) {
            throw std::runtime_error("Duplicate place in RuntimeConfig: " + p.place.to_string());
        }
    }
}

// --- State Snapshot ---

void PlaceState::validate() const {
    place.validate();
}

void WorkerState::validate() const {
    worker.validate();
    session.validate();
    std::set<DistributedPlace> seen_places;
    for (const auto& p : places) {
        p.validate();
        if (p.place.worker != worker) {
            throw std::runtime_error("PlaceState worker mismatch in WorkerState");
        }
        if (!seen_places.insert(p.place).second) {
            throw std::runtime_error("Duplicate place in WorkerState: " + p.place.to_string());
        }
    }
}

void RuntimeStateSnapshot::validate() const {
    std::set<WorkerId> seen_workers;
    std::set<WorkerSessionId> seen_sessions;
    for (const auto& w : workers) {
        w.validate();
        if (!seen_workers.insert(w.worker).second) {
            throw std::runtime_error("Duplicate worker in RuntimeStateSnapshot: " + w.worker.to_string());
        }
        if (!seen_sessions.insert(w.session).second) {
            throw std::runtime_error("Duplicate session in RuntimeStateSnapshot: " + w.session.to_string());
        }
    }
}

// --- Planning Context ---

void RuntimePlanningContext::validate() const {
    if (!config) {
        throw std::runtime_error("RuntimePlanningContext config is null");
    }
    if (!state) {
        throw std::runtime_error("RuntimePlanningContext state is null");
    }
    if (!capabilities) {
        throw std::runtime_error("RuntimePlanningContext capabilities is null");
    }
    if (epoch != state->epoch) {
        throw std::runtime_error("RuntimePlanningContext epoch mismatch with state snapshot");
    }

    config->validate();
    state->validate();
    capabilities->validate();

    config->validate_against_capabilities(*capabilities);
    state->validate_against_capabilities(*capabilities);
}

// --- Execution Plan ---

void TaskNodeSpec::validate() const {
    place.validate();
    if (kind == TaskKind::Unknown) {
        throw std::runtime_error("TaskNodeSpec kind cannot be Unknown");
    }
}

void RemoteDependency::validate() const {
    if (producer_task == 0) {
        throw std::runtime_error("RemoteDependency producer_task cannot be 0");
    }
    if (consumer_task == 0) {
        throw std::runtime_error("RemoteDependency consumer_task cannot be 0");
    }
    src_worker.validate();
    src_session.validate();
    dst_worker.validate();
    dst_session.validate();
    if (src_worker == dst_worker) {
        throw std::runtime_error("RemoteDependency src_worker and dst_worker must be different");
    }
    transfer.validate();
    if (transfer.scope != TransferScope::Remote) {
        throw std::runtime_error("RemoteDependency transfer scope must be Remote");
    }
    if (transfer.src_place.worker != src_worker) {
        throw std::runtime_error("RemoteDependency transfer src_place worker mismatch");
    }
    if (transfer.dst_place.worker != dst_worker) {
        throw std::runtime_error("RemoteDependency transfer dst_place worker mismatch");
    }
}

void WorkerPlanFragment::validate() const {
    worker.validate();
    session.validate();
    std::set<TaskId> seen_tasks;
    for (const auto& t : local_tasks) {
        t.validate();
        if (t.id == 0) {
            throw std::runtime_error("TaskId 0 is not allowed in WorkerPlanFragment");
        }
        if (t.place.worker != worker) {
            throw std::runtime_error("TaskNodeSpec place worker mismatch in WorkerPlanFragment");
        }
        if (!seen_tasks.insert(t.id).second) {
            throw std::runtime_error("Duplicate task ID in WorkerPlanFragment: " + std::to_string(t.id));
        }
    }
    for (const auto& ri : remote_inputs) {
        ri.validate();
        if (ri.dst_worker != worker || ri.dst_session != session) {
            throw std::runtime_error("WorkerPlanFragment remote_input destination mismatch");
        }
    }
    for (const auto& ro : remote_outputs) {
        ro.validate();
        if (ro.src_worker != worker || ro.src_session != session) {
            throw std::runtime_error("WorkerPlanFragment remote_output source mismatch");
        }
    }
}

void ExecutionPlan::validate_against_context(const RuntimePlanningContext& context) const {
    validate();
    if (epoch != context.epoch) {
        throw std::runtime_error("ExecutionPlan epoch mismatch with context");
    }

    for (const auto& f : worker_fragments) {
        bool worker_found = false;
        for (const auto& ws : context.state->workers) {
            if (ws.worker == f.worker) {
                if (ws.session != f.session) {
                    throw std::runtime_error("Fragment worker session mismatch: " + f.worker.to_string());
                }
                worker_found = true;
                break;
            }
        }
        if (!worker_found) {
            throw std::runtime_error("Fragment worker not found in context state: " + f.worker.to_string());
        }

        // Capabilities must also contain the worker (implied by state validation against capabilities in context)
        const WorkerCapabilities* worker_caps = nullptr;
        for (const auto& w : context.capabilities->workers) {
            if (w.worker == f.worker) {
                worker_caps = &w;
                break;
            }
        }
        if (!worker_caps) {
            throw std::runtime_error("Fragment worker not found in capabilities: " + f.worker.to_string());
        }

        for (const auto& t : f.local_tasks) {
            // task place must exist in capabilities
            const PlaceCapabilities* place_caps = nullptr;
            for (const auto& pc : worker_caps->places) {
                if (pc.place == t.place) {
                    place_caps = &pc;
                    break;
                }
            }
            if (!place_caps) {
                throw std::runtime_error("Task place not found in capabilities: " + t.place.to_string());
            }

            // task place must exist in state
            const PlaceState* place_state = nullptr;
            for (const auto& ws : context.state->workers) {
                if (ws.worker == f.worker) {
                    for (const auto& ps : ws.places) {
                        if (ps.place == t.place) {
                            place_state = &ps;
                            break;
                        }
                    }
                }
                if (place_state) break;
            }
            if (!place_state) {
                throw std::runtime_error("Task place not found in state: " + t.place.to_string());
            }

            // task place must be available
            if (!place_state->available) {
                throw std::runtime_error("Task assigned to unavailable place: " + t.place.to_string());
            }

            // task kind must be supported
            if (!place_caps->supported_task_kinds.empty()) {
                bool kind_supported = false;
                for (auto sk : place_caps->supported_task_kinds) {
                    if (sk == t.kind) {
                        kind_supported = true;
                        break;
                    }
                }
                if (!kind_supported) {
                    throw std::runtime_error("Task kind " + std::string(task_kind_name(t.kind)) + " not supported by " + t.place.to_string());
                }
            }

            // check disabled place in config
            for (const auto& pc : context.config->places) {
                if (pc.place == t.place) {
                    if (!pc.enabled) {
                        throw std::runtime_error("Task assigned to disabled place: " + t.place.to_string());
                    }
                    break;
                }
            }
        }
    }
}

void ExecutionPlan::validate() const {
    std::set<std::pair<WorkerId, WorkerSessionId>> seen_worker_sessions;
    std::set<TaskId> seen_tasks;
    for (const auto& f : worker_fragments) {
        f.validate();
        if (f.epoch != epoch) {
            throw std::runtime_error("WorkerPlanFragment epoch mismatch in ExecutionPlan");
        }
        if (!seen_worker_sessions.insert({f.worker, f.session}).second) {
            throw std::runtime_error("Duplicate worker fragment in ExecutionPlan: " + f.worker.to_string());
        }
        for (const auto& t : f.local_tasks) {
            if (!seen_tasks.insert(t.id).second) {
                throw std::runtime_error("Duplicate task ID across fragments in ExecutionPlan: " + std::to_string(t.id));
            }
        }
    }
}

// --- Transfer Plan ---

const char* transfer_scope_name(TransferScope scope) {
    switch (scope) {
        case TransferScope::Local: return "Local";
        case TransferScope::Remote: return "Remote";
    }
    return "Unknown";
}

TransferScope classify_transfer_scope(
    const DistributedPlace& src,
    const DistributedPlace& dst) {
    return (src.worker == dst.worker) ? TransferScope::Local : TransferScope::Remote;
}

const char* transfer_kind_name(TransferKind kind) {
    switch (kind) {
        case TransferKind::Tensor: return "Tensor";
        case TransferKind::KvPage: return "KvPage";
        case TransferKind::ExpertActivation: return "ExpertActivation";
        case TransferKind::ExpertOutput: return "ExpertOutput";
        case TransferKind::WeightShard: return "WeightShard";
        case TransferKind::RequestState: return "RequestState";
    }
    return "Unknown";
}

void TransferPlan::validate() const {
    src_place.validate();
    dst_place.validate();
    if (scope != classify_transfer_scope(src_place, dst_place)) {
        throw std::runtime_error("TransferPlan scope mismatch with src/dst places");
    }
    if (bytes == 0) {
        throw std::runtime_error("TransferPlan bytes cannot be zero");
    }
}

} // namespace vulformer
