add_library(vulformer_deepseek_common_objects OBJECT
    deepseek_service_composition.cpp)

add_library(vulformer_deepseek_service_composition INTERFACE)
target_sources(vulformer_deepseek_service_composition INTERFACE
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/deepseek_service_composition.hpp>"
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/deepseek_service_composition_impl.hpp>")
target_include_directories(vulformer_deepseek_service_composition INTERFACE
    "${CMAKE_SOURCE_DIR}/include"
    "${CMAKE_SOURCE_DIR}/src/libvulformer"
    "${CMAKE_SOURCE_DIR}/external/tlfloat/src/include"
    "${CMAKE_BINARY_DIR}/external/tlfloat/include"
    "${CMAKE_SOURCE_DIR}/external/nlohmann-json/include"
    "${CMAKE_BINARY_DIR}/gen_include")
target_link_libraries(vulformer_deepseek_service_composition INTERFACE
    vulformer_deepseek_common_objects)

vulformer_configure_architecture_target(vulformer_deepseek_common_objects)
target_link_libraries(vulformer_deepseek_common_objects PRIVATE
    vulformer_checked
    vulformer_tensor)

foreach(version IN ITEMS v2 v3)
    set(deepseek_package_adapters)
    if(version STREQUAL "v2")
        add_library(vulformer_deepseek_v2_source_adapter_objects OBJECT
            deepseek_v2_execution_adapter.cpp
            deepseek_v2_vulkan_profile_adapter.cpp)
        vulformer_configure_architecture_target(
            vulformer_deepseek_v2_source_adapter_objects)
        target_link_libraries(vulformer_deepseek_v2_source_adapter_objects PRIVATE
            vulformer_deepseek_v2_package_objects
            vulformer_dense_transformer_model_objects
            vulformer_transformer_vulkan_profile_objects
            vulformer_checked
            vulformer_model_weight
            vulformer_tensor)
        vulformer_register_architecture_role(
            vulformer_deepseek_v2_source_adapter_objects
            deepseek-v2 package-provider-adapter)
        list(APPEND deepseek_package_adapters
            vulformer_deepseek_v2_source_adapter_objects)
        add_library(vulformer_deepseek_v2_gguf_adapter_objects OBJECT
            deepseek_v2_gguf_model_adapter.cpp)
        vulformer_configure_architecture_target(
            vulformer_deepseek_v2_gguf_adapter_objects)
        target_link_libraries(vulformer_deepseek_v2_gguf_adapter_objects PRIVATE
            vulformer_deepseek_v2_package_objects
            vulformer_cpu_provider
            vulformer_gguf_model
            vulformer_rotary_model)
        vulformer_register_architecture_role(
            vulformer_deepseek_v2_gguf_adapter_objects
            deepseek-v2 package-provider-adapter)
        list(APPEND deepseek_package_adapters
            vulformer_deepseek_v2_gguf_adapter_objects)
    endif()
    add_library(vulformer_deepseek_${version}_package_objects OBJECT
        deepseek_${version}_model_package.cpp)
    vulformer_configure_architecture_target(
        vulformer_deepseek_${version}_package_objects)
    target_link_libraries(vulformer_deepseek_${version}_package_objects PRIVATE
        vulformer_checked
        vulformer_execution_protocol
        vulformer_file_io
        vulformer_hf_model
        vulformer_identity
        vulformer_model_instance
        vulformer_model_weight
        vulformer_tensor
        nlohmann_json::nlohmann_json)

    add_library(vulformer_deepseek_${version}_semantic_objects OBJECT
        deepseek_${version}_model_execution.cpp
        deepseek_${version}_operation_executor.cpp)
    vulformer_configure_architecture_target(
        vulformer_deepseek_${version}_semantic_objects)
    target_link_libraries(vulformer_deepseek_${version}_semantic_objects PRIVATE
        vulformer_deepseek_${version}_package_objects
        vulformer_operation_driver_contract_objects
        vulformer_checked
        vulformer_cpu_provider
        vulformer_execution_protocol
        vulformer_request_progression
        vulformer_tensor)

    add_library(vulformer_deepseek_${version}_execution_objects OBJECT
        deepseek_${version}_m17_execution.cpp)
    vulformer_configure_architecture_target(
        vulformer_deepseek_${version}_execution_objects)
    target_link_libraries(vulformer_deepseek_${version}_execution_objects PRIVATE
        vulformer_deepseek_${version}_package_objects
        vulformer_deepseek_${version}_semantic_objects
        vulformer_architecture_semantics
        vulformer_checked
        vulformer_cpu_provider
        vulformer_execution_protocol
        vulformer_request_progression
        vulformer_restricted_coroutine
        vulformer_scheduler
        vulformer_tensor)

    add_library(vulformer_deepseek_${version}_service_objects OBJECT
        deepseek_${version}_multi_request_service.cpp)
    vulformer_configure_architecture_target(
        vulformer_deepseek_${version}_service_objects)
    target_link_libraries(vulformer_deepseek_${version}_service_objects PRIVATE
        vulformer_deepseek_${version}_package_objects
        vulformer_deepseek_${version}_semantic_objects
        vulformer_deepseek_${version}_execution_objects
        vulformer_deepseek_service_composition
        vulformer_checked
        vulformer_cpu_provider
        vulformer_execution_protocol
        vulformer_physical_operation
        vulformer_request_progression
        vulformer_scheduler
        vulformer_service_runtime
        vulformer_tensor
        vulformer_vulkan_provider
        Threads::Threads)

    vulformer_register_architecture_role(
        vulformer_deepseek_${version}_package_objects
        deepseek-${version} package)
    vulformer_register_architecture_role(
        vulformer_deepseek_${version}_semantic_objects
        deepseek-${version} model-operation)
    vulformer_register_architecture_role(
        vulformer_deepseek_${version}_execution_objects
        deepseek-${version} semantic-physical)
    vulformer_register_architecture_role(
        vulformer_deepseek_${version}_service_objects
        deepseek-${version} service)
    vulformer_register_architecture_family(deepseek-${version} TARGETS
        ${deepseek_package_adapters}
        vulformer_deepseek_${version}_package_objects
        vulformer_deepseek_${version}_semantic_objects
        vulformer_deepseek_${version}_execution_objects
        vulformer_deepseek_${version}_service_objects)
endforeach()

vulformer_register_architecture_role(vulformer_deepseek_common_objects
    common deepseek-service-mechanism)
vulformer_register_architecture_role(vulformer_deepseek_service_composition
    common deepseek-service-interface)
