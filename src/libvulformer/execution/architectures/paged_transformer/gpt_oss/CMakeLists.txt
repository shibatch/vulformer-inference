add_library(vulformer_gpt_oss_package_objects OBJECT
    gpt_oss_model_package.cpp
    gpt_oss_packed_cpu_model_package.cpp
    gpt_oss_production_assets.cpp)
vulformer_configure_architecture_target(vulformer_gpt_oss_package_objects)
target_link_libraries(vulformer_gpt_oss_package_objects PRIVATE
    vulformer_transformer_vulkan_profile_objects
    vulformer_checked
    vulformer_execution_protocol
    vulformer_file_io
    vulformer_rotary_model
    vulformer_gpt_oss_model
    vulformer_gguf_model
    vulformer_cpu_provider
    vulformer_hf_model
    vulformer_identity
    vulformer_model_instance
    nlohmann_json::nlohmann_json)

add_library(vulformer_gpt_oss_semantic_objects OBJECT
    cpu_float32_gpt_oss_attention.cpp
    cpu_float32_gpt_oss_sliding_attention.cpp
    gpt_oss_attention_coroutine.cpp
    gpt_oss_model_semantic_preparation.cpp
    gpt_oss_semantic_program.cpp)
vulformer_configure_architecture_target(vulformer_gpt_oss_semantic_objects)
target_link_libraries(vulformer_gpt_oss_semantic_objects PRIVATE
    vulformer_gpt_oss_package_objects
    vulformer_architecture_semantics
    vulformer_checked
    vulformer_execution_protocol
    vulformer_paged_transformer_common_objects
    vulformer_request_progression
    vulformer_restricted_coroutine
    vulformer_routed_expert_architecture_objects)

add_library(vulformer_gpt_oss_physical_objects OBJECT
    gpt_oss_complete_model_execution.cpp
    gpt_oss_operation_executors.cpp
    gpt_oss_physical_rendezvous.cpp
    gpt_oss_request_transaction.cpp)
vulformer_configure_architecture_target(vulformer_gpt_oss_physical_objects)
target_link_libraries(vulformer_gpt_oss_physical_objects PRIVATE
    vulformer_gpt_oss_package_objects
    vulformer_gpt_oss_semantic_objects
    vulformer_operation_driver_contract_objects
    vulformer_paged_transformer_common_objects
    vulformer_routed_expert_architecture_objects
    vulformer_architecture_semantics
    vulformer_checked
    vulformer_cpu_provider
    vulformer_execution_protocol
    vulformer_physical_operation
    vulformer_request_progression
    vulformer_restricted_coroutine
    vulformer_scheduler
    vulformer_vulkan_provider
    Threads::Threads)

add_library(vulformer_gpt_oss_service_objects OBJECT
    gpt_oss_multi_request_service.cpp)
vulformer_configure_architecture_target(vulformer_gpt_oss_service_objects)
target_link_libraries(vulformer_gpt_oss_service_objects PRIVATE
    vulformer_gpt_oss_package_objects
    vulformer_gpt_oss_semantic_objects
    vulformer_gpt_oss_physical_objects
    vulformer_paged_transformer_common_objects
    vulformer_checked
    vulformer_cpu_provider
    vulformer_execution_protocol
    vulformer_physical_operation
    vulformer_scheduler
    vulformer_service_runtime
    vulformer_vulkan_provider)

vulformer_register_architecture_role(vulformer_gpt_oss_package_objects
    gpt-oss package-provider-adapter)
vulformer_register_architecture_role(vulformer_gpt_oss_semantic_objects
    gpt-oss semantic-provider-preparation)
vulformer_register_architecture_role(vulformer_gpt_oss_physical_objects
    gpt-oss physical-transaction)
vulformer_register_architecture_role(vulformer_gpt_oss_service_objects
    gpt-oss service)
vulformer_register_architecture_family(gpt-oss TARGETS
    vulformer_gpt_oss_package_objects
    vulformer_gpt_oss_semantic_objects
    vulformer_gpt_oss_physical_objects
    vulformer_gpt_oss_service_objects)
