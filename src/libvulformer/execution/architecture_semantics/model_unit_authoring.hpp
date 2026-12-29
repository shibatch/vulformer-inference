#pragma once

#include "execution/request_progression/model_execution_unit_controller.hpp"

#include <memory>
#include <stdexcept>
#include <utility>

namespace vulformer {

template <class Plan, class TaskFactory>
void start_model_unit(ModelExecutionUnitController &controller,
                      std::shared_ptr<const Plan> plan,
                      TaskFactory &&make_task) {
  if (!plan)
    throw std::runtime_error("model unit start has no execution plan");
  controller.validate_start_preflight();
  plan->validate_against(controller.bindings());
  controller.start_current_unit(
      std::forward<TaskFactory>(make_task)(std::move(plan)));
}

} // namespace vulformer
