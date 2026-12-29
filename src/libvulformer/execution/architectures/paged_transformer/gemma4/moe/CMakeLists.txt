add_library(vulformer_gemma4_moe_package_objects OBJECT
    gemma4_moe_model_package.cpp
    gemma4_moe_production_assets.cpp)
vulformer_configure_architecture_target(
    vulformer_gemma4_moe_package_objects)
target_link_libraries(vulformer_gemma4_moe_package_objects PRIVATE
    vulformer_cpu_provider
    vulformer_transformer_vulkan_model_adapter_objects
    vulformer_dense_transformer_model_objects
    vulformer_gemma4_common_architecture_objects
    vulformer_checked
    vulformer_execution_protocol
    vulformer_file_io
    vulformer_hf_model
    vulformer_model_instance
    nlohmann_json::nlohmann_json)

add_library(vulformer_gemma4_moe_execution_objects OBJECT
    gemma4_moe_m17_execution.cpp)
vulformer_configure_architecture_target(
    vulformer_gemma4_moe_execution_objects)
target_link_libraries(vulformer_gemma4_moe_execution_objects PRIVATE
    vulformer_gemma4_moe_package_objects
    vulformer_dense_transformer_model_objects
    vulformer_paged_transformer_common_objects
    vulformer_gemma4_common_architecture_objects
    vulformer_architecture_semantics
    vulformer_checked
    vulformer_cpu_provider
    vulformer_execution_protocol
    vulformer_physical_operation
    vulformer_request_progression
    vulformer_vulkan_provider
    Threads::Threads)

add_library(vulformer_gemma4_moe_service_objects OBJECT
    gemma4_moe_multi_request_service.cpp)
vulformer_configure_architecture_target(
    vulformer_gemma4_moe_service_objects)
target_link_libraries(vulformer_gemma4_moe_service_objects PRIVATE
    vulformer_gemma4_moe_package_objects
    vulformer_gemma4_moe_execution_objects
    vulformer_paged_transformer_service_objects
    vulformer_dense_transformer_model_objects
    vulformer_paged_transformer_common_objects
    vulformer_gemma4_common_architecture_objects
    vulformer_checked
    vulformer_cpu_provider
    vulformer_execution_protocol
    vulformer_physical_operation
    vulformer_request_progression
    vulformer_service_runtime
    vulformer_vulkan_provider
    Threads::Threads)

# GGUF source adaptation includes small parameter and PLE conversion through
# the common numerical owner; it is distinct from a provider-free package.
vulformer_register_architecture_role(vulformer_gemma4_moe_package_objects
    gemma4-moe package-provider-adapter)
vulformer_register_architecture_role(vulformer_gemma4_moe_execution_objects
    gemma4-moe semantic-physical)
vulformer_register_architecture_role(vulformer_gemma4_moe_service_objects
    gemma4-moe service)
vulformer_register_architecture_family(gemma4-moe TARGETS
    vulformer_gemma4_moe_package_objects
    vulformer_gemma4_moe_execution_objects
    vulformer_gemma4_moe_service_objects)
