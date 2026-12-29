#include "task_graph.hpp"
#include <stdexcept>
#include <algorithm>

namespace vulformer {

TaskNodeId TaskGraph::add_node(std::shared_ptr<TaskGraphNode> node) {
    if (!node) {
        throw std::runtime_error("TaskGraph::add_node: node is null");
    }
    TaskNodeId id{nodes_.size()};
    nodes_.push_back({std::move(node), {}, 0});
    return id;
}

void TaskGraph::add_dependency(TaskNodeId before, TaskNodeId after) {
    if (before.value >= nodes_.size()) {
        throw std::runtime_error("TaskGraph::add_dependency: invalid before node id");
    }
    if (after.value >= nodes_.size()) {
        throw std::runtime_error("TaskGraph::add_dependency: invalid after node id");
    }
    if (before == after) {
        throw std::runtime_error("TaskGraph::add_dependency: self dependency is not allowed");
    }

    auto& successors = nodes_[before.value].successors;
    if (std::find(successors.begin(), successors.end(), after) == successors.end()) {
        successors.push_back(after);
        nodes_[after.value].in_degree++;
    }
}

std::size_t TaskGraph::node_count() const {
    return nodes_.size();
}

} // namespace vulformer
