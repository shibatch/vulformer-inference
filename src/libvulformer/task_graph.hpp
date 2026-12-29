#pragma once

#include <string_view>
#include <memory>
#include <vector>
#include <cstddef>
#include <stdexcept>

namespace vulformer {

class TaskGraph;

/**
 * @brief Interface for submitting task graphs during execution.
 */
class ITaskGraphSubmitter {
public:
    virtual ~ITaskGraphSubmitter() = default;
    virtual void submit_graph(const TaskGraph& graph) = 0;
};

/**
 * @brief Minimal execution context for tasks.
 * Will be expanded in future PRs with resources like GPU queues, debug recorders, etc.
 */
class TaskExecutionContext {
public:
    TaskExecutionContext() = default;
    explicit TaskExecutionContext(ITaskGraphSubmitter* submitter) : submitter_(submitter) {}

    /**
     * @brief Submits a task graph for execution.
     * The submitted graph will be executed by the current scheduler session.
     * @throws std::runtime_error if no active task graph submitter is attached.
     */
    void submit_graph(const TaskGraph& graph) {
        if (!submitter_) {
            throw std::runtime_error(
                "TaskExecutionContext::submit_graph: no active task graph submitter"
            );
        }
        submitter_->submit_graph(graph);
    }

private:
    ITaskGraphSubmitter* submitter_ = nullptr;
};

/**
 * @brief Lightweight identifier for a node in a TaskGraph.
 */
struct TaskNodeId {
    std::size_t value;

    bool operator==(const TaskNodeId& other) const { return value == other.value; }
    bool operator!=(const TaskNodeId& other) const { return !(*this == other); }
    bool operator<(const TaskNodeId& other) const { return value < other.value; }
};

/**
 * @brief Abstract base class for a task in the dependency graph.
 */
class TaskGraphNode {
public:
    virtual ~TaskGraphNode() = default;

    virtual std::string_view debug_name() const = 0;
    virtual void run(TaskExecutionContext& context) = 0;
};

/**
 * @brief Owns TaskGraphNodes and manages dependency edges between them.
 */
class TaskGraph {
public:
    TaskGraph() = default;

    /**
     * @brief Adds a node to the graph.
     * @throws std::runtime_error if node is null.
     */
    TaskNodeId add_node(std::shared_ptr<TaskGraphNode> node);

    /**
     * @brief Adds a dependency between two nodes.
     * 'before' must complete before 'after' can run.
     * Idempotent: adding the same dependency twice has no additional effect.
     * @throws std::runtime_error if IDs are invalid or if a self-dependency is attempted.
     */
    void add_dependency(TaskNodeId before, TaskNodeId after);

    std::size_t node_count() const;

    struct NodeEntry {
        std::shared_ptr<TaskGraphNode> node;
        std::vector<TaskNodeId> successors;
        std::size_t in_degree = 0;
    };

    const std::vector<NodeEntry>& nodes() const { return nodes_; }

private:
    std::vector<NodeEntry> nodes_;
};

} // namespace vulformer
