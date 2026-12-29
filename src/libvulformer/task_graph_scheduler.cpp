#include "task_graph_scheduler.hpp"
#include <queue>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <thread>
#include <stdexcept>
#include <algorithm>

namespace vulformer {

TaskGraphSchedulerSession::TaskGraphSchedulerSession(TaskGraphSchedulerOptions options)
    : options_(options) {
}

void TaskGraphSchedulerSession::submit_graph(const TaskGraph& graph) {
    std::lock_guard<std::mutex> lock(mutex_);

    if (options_.fail_fast && failure_occurred_) {
        return;
    }

    std::size_t offset = nodes_.size();
    std::size_t new_node_count = graph.node_count();

    if (new_node_count == 0) return;

    for (const auto& node_entry : graph.nodes()) {
        SessionNodeEntry session_node;
        session_node.node = node_entry.node;
        session_node.in_degree = node_entry.in_degree;
        for (auto successor_id : node_entry.successors) {
            session_node.successors.push_back(successor_id.value + offset);
        }
        nodes_.push_back(std::move(session_node));
    }

    for (std::size_t i = 0; i < new_node_count; ++i) {
        if (nodes_[offset + i].in_degree == 0) {
            ready_queue_.push(offset + i);
        }
    }

    nodes_remaining_ += new_node_count;
    result_.total_count += new_node_count;
    cv_.notify_all();
}

TaskGraphRunResult TaskGraphSchedulerSession::run_until_idle(TaskExecutionContext& context) {
    // Note: context should be initialized with this session as submitter.
    // We expect the caller to do that.

    if (options_.mode == TaskGraphSchedulerMode::Serial) {
        while (true) {
            std::size_t idx;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                if (ready_queue_.empty()) {
                    if (nodes_remaining_ > 0 && !failure_occurred_) {
                        result_.cycle_detected = true;
                        result_.error_message = "cycle detected";
                    }
                    break;
                }
                if (options_.fail_fast && failure_occurred_) {
                    break;
                }
                idx = ready_queue_.front();
                ready_queue_.pop();
                processed_count_++;
            }

            try {
                nodes_[idx].node->run(context);
                {
                    std::lock_guard<std::mutex> lock(mutex_);
                    result_.completed_count++;
                    for (auto successor_idx : nodes_[idx].successors) {
                        if (--nodes_[successor_idx].in_degree == 0) {
                            ready_queue_.push(successor_idx);
                        }
                    }
                    nodes_remaining_--;
                }
            } catch (const std::exception& e) {
                failure_occurred_ = true;
                std::lock_guard<std::mutex> lock(mutex_);
                result_.failed_count++;
                result_.failed_node_debug_name = nodes_[idx].node->debug_name();
                result_.error_message = e.what();
                nodes_remaining_--;
            } catch (...) {
                failure_occurred_ = true;
                std::lock_guard<std::mutex> lock(mutex_);
                result_.failed_count++;
                result_.failed_node_debug_name = nodes_[idx].node->debug_name();
                result_.error_message = "Unknown exception";
                nodes_remaining_--;
            }
        }
        result_.skipped_count = result_.total_count - result_.completed_count - result_.failed_count;
    } else { // Parallel
        auto worker = [&]() {
            while (true) {
                std::size_t idx;
                std::shared_ptr<TaskGraphNode> node;
                {
                    std::unique_lock<std::mutex> lock(mutex_);
                    cv_.wait(lock, [&] {
                        if (nodes_remaining_ == 0) return true;
                        if (options_.fail_fast && failure_occurred_) return true;
                        if (!ready_queue_.empty()) return true;
                        if (active_workers_ == 0 && ready_queue_.empty()) return true;
                        return false;
                    });

                    if (nodes_remaining_ == 0 || (options_.fail_fast && failure_occurred_)) {
                        return;
                    }

                    if (ready_queue_.empty()) {
                        // Cycle detected
                        return;
                    }

                    idx = ready_queue_.front();
                    ready_queue_.pop();
                    node = nodes_[idx].node;
                    active_workers_++;
                    processed_count_++;
                }

                try {
                    node->run(context);
                    {
                        std::lock_guard<std::mutex> lock(mutex_);
                        result_.completed_count++;
                        for (auto successor_idx : nodes_[idx].successors) {
                            if (--nodes_[successor_idx].in_degree == 0) {
                                ready_queue_.push(successor_idx);
                            }
                        }
                    }
                } catch (const std::exception& e) {
                    failure_occurred_ = true;
                    std::lock_guard<std::mutex> lock(mutex_);
                    result_.failed_count++;
                    if (result_.failed_node_debug_name.empty()) {
                        result_.failed_node_debug_name = node->debug_name();
                        result_.error_message = e.what();
                    }
                } catch (...) {
                    failure_occurred_ = true;
                    std::lock_guard<std::mutex> lock(mutex_);
                    result_.failed_count++;
                    if (result_.failed_node_debug_name.empty()) {
                        result_.failed_node_debug_name = node->debug_name();
                        result_.error_message = "Unknown exception";
                    }
                }

                {
                    std::lock_guard<std::mutex> lock(mutex_);
                    active_workers_--;
                    nodes_remaining_--;
                    cv_.notify_all();
                }
            }
        };

        std::size_t num_threads = std::max<std::size_t>(1, options_.max_workers);
        std::vector<std::thread> threads;
        for (std::size_t i = 0; i < num_threads; ++i) {
            threads.emplace_back(worker);
        }

        for (auto& t : threads) {
            t.join();
        }

        if (processed_count_ < result_.total_count && !failure_occurred_) {
            result_.cycle_detected = true;
            result_.error_message = "cycle detected";
        }
        result_.skipped_count = result_.total_count - result_.completed_count - result_.failed_count;
    }

    return result_;
}

TaskGraphScheduler::TaskGraphScheduler(TaskGraphSchedulerOptions options)
    : options_(options) {
}

TaskGraphRunResult TaskGraphScheduler::run(const TaskGraph& graph, TaskExecutionContext& outer_context) {
    TaskGraphSchedulerSession session(options_);
    session.submit_graph(graph);

    // We need to provide a context that can submit back to this session.
    TaskExecutionContext session_context(&session);
    // Copy any future state from outer_context if needed (none currently)

    return session.run_until_idle(session_context);
}

} // namespace vulformer
