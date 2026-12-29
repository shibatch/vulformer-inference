#pragma once

#include "task_graph.hpp"
#include <string>
#include <optional>
#include <queue>
#include <mutex>
#include <condition_variable>
#include <atomic>

namespace vulformer {

enum class TaskGraphSchedulerMode {
    Serial,
    Parallel,
};

struct TaskGraphSchedulerOptions {
    TaskGraphSchedulerMode mode = TaskGraphSchedulerMode::Serial;
    std::size_t max_workers = 1;
    bool fail_fast = true;
};

struct TaskGraphRunResult {
    std::size_t total_count = 0;
    std::size_t completed_count = 0;
    std::size_t failed_count = 0;
    std::size_t skipped_count = 0;
    bool cycle_detected = false;
    std::string failed_node_debug_name;
    std::string error_message;
};

class TaskGraphSchedulerSession : public ITaskGraphSubmitter {
public:
    explicit TaskGraphSchedulerSession(TaskGraphSchedulerOptions options);

    void submit_graph(const TaskGraph& graph) override;
    TaskGraphRunResult run_until_idle(TaskExecutionContext& context);

private:
    struct SessionNodeEntry {
        std::shared_ptr<TaskGraphNode> node;
        std::vector<std::size_t> successors;
        std::size_t in_degree = 0;
    };

    TaskGraphSchedulerOptions options_;
    std::vector<SessionNodeEntry> nodes_;

    std::mutex mutex_;
    std::condition_variable cv_;
    std::queue<std::size_t> ready_queue_;
    std::size_t active_workers_ = 0;
    std::size_t nodes_remaining_ = 0;
    std::size_t processed_count_ = 0;
    std::atomic<bool> failure_occurred_{false};
    TaskGraphRunResult result_;
};

class TaskGraphScheduler {
public:
    explicit TaskGraphScheduler(TaskGraphSchedulerOptions options = {});

    TaskGraphRunResult run(const TaskGraph& graph, TaskExecutionContext& context);

private:
    TaskGraphSchedulerOptions options_;
};

} // namespace vulformer
