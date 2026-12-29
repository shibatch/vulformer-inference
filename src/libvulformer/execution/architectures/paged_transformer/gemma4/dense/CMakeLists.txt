add_library(vulformer_gemma4_dense_package_objects OBJECT
    gemma4_dense_execution_adapter.cpp
    gemma4_dense_model_loader.cpp
    gemma4_dense_model_package.cpp)
vulformer_configure_architecture_target(vulformer_gemma4_dense_package_objects)
target_link_libraries(vulformer_gemma4_dense_package_objects PRIVATE
    vulformer_dense_transformer_model_objects
    vulformer_model_weight
    vulformer_checked
    vulformer_execution_protocol
    vulformer_gguf_model
    vulformer_hf_model
    vulformer_model_instance
    vulformer_tensor
    nlohmann_json::nlohmann_json)

add_library(vulformer_gemma4_dense_semantic_objects OBJECT
    gemma4_cached_model_execution.cpp
    gemma4_embedding_finalization_coroutine.cpp
    gemma4_layer_coroutine.cpp)
vulformer_configure_architecture_target(vulformer_gemma4_dense_semantic_objects)
target_link_libraries(vulformer_gemma4_dense_semantic_objects PRIVATE
    vulformer_gemma4_dense_package_objects
    vulformer_operation_driver_contract_objects
    vulformer_paged_transformer_common_objects
    vulformer_gemma4_common_architecture_objects
    vulformer_architecture_semantics
    vulformer_cpu_provider
    vulformer_execution_protocol
    vulformer_request_progression
    vulformer_restricted_coroutine
    vulformer_tensor)

add_library(vulformer_gemma4_dense_physical_objects OBJECT
    gemma4_dense_physical_execution.cpp
    gemma4_dense_vulkan_profile_adapter.cpp
    gemma4_m17_operation_runnables.cpp)
vulformer_configure_architecture_target(vulformer_gemma4_dense_physical_objects)
target_link_libraries(vulformer_gemma4_dense_physical_objects PRIVATE
    vulformer_transformer_vulkan_model_adapter_objects
    vulformer_gemma4_dense_package_objects
    vulformer_operation_driver_contract_objects
    vulformer_paged_transformer_common_objects
    vulformer_gemma4_common_architecture_objects
    vulformer_architecture_semantics
    vulformer_checked
    vulformer_cpu_provider
    vulformer_execution_protocol
    vulformer_physical_operation
    vulformer_scheduler
    vulformer_tensor
    vulformer_vulkan_provider
    Threads::Threads)

add_library(vulformer_gemma4_dense_service_objects OBJECT
    gemma4_multi_request_service.cpp
    gemma4_generation_policy.cpp)
vulformer_configure_architecture_target(vulformer_gemma4_dense_service_objects)
target_link_libraries(vulformer_gemma4_dense_service_objects PRIVATE
    vulformer_gemma4_dense_package_objects
    vulformer_gemma4_dense_semantic_objects
    vulformer_gemma4_dense_physical_objects
    vulformer_operation_driver_contract_objects
    vulformer_paged_transformer_common_objects
    vulformer_gemma4_common_architecture_objects
    vulformer_architecture_semantics
    vulformer_checked
    vulformer_cpu_provider
    vulformer_execution_protocol
    vulformer_physical_operation
    vulformer_request_progression
    vulformer_restricted_coroutine
    vulformer_scheduler
    vulformer_service_runtime
    vulformer_tensor
    vulformer_vulkan_provider
    nlohmann_json::nlohmann_json
    Threads::Threads)

vulformer_register_architecture_role(vulformer_gemma4_dense_package_objects
    gemma4-dense package-provider-adapter)
# Cached/layer constructors prepare immutable CPU primitive descriptions;
# execution remains in the physical owner, as in common dense preparation.
vulformer_register_architecture_role(vulformer_gemma4_dense_semantic_objects
    gemma4-dense semantic-provider-preparation)
vulformer_register_architecture_role(vulformer_gemma4_dense_physical_objects
    gemma4-dense physical)
vulformer_register_architecture_role(vulformer_gemma4_dense_service_objects
    gemma4-dense service)
vulformer_register_architecture_family(gemma4-dense TARGETS
    vulformer_gemma4_dense_package_objects
    vulformer_gemma4_dense_semantic_objects
    vulformer_gemma4_dense_physical_objects
    vulformer_gemma4_dense_service_objects)
