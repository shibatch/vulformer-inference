add_library(vulformer_routed_expert_architecture_objects OBJECT
    cpu_float32_routed_experts.cpp
    routed_expert_operation_executor.cpp)
vulformer_configure_architecture_target(
    vulformer_routed_expert_architecture_objects)
target_link_libraries(vulformer_routed_expert_architecture_objects PRIVATE
    vulformer_operation_driver_contract_objects
    vulformer_paged_transformer_common_objects
    vulformer_checked
    vulformer_diagnostic_timing
    vulformer_execution_protocol
    vulformer_request_progression
    vulformer_tensor)

vulformer_register_architecture_role(vulformer_routed_expert_architecture_objects
    common routed-expert-mechanism)
