# One cold semantic/source owner. Its direct tests and companion do not link
# CPU/Vulkan preparation or the aggregate engine archive.
add_library(vulformer_transformer_description_objects OBJECT
    transformer_execution_description.cpp)
set_target_properties(vulformer_transformer_description_objects PROPERTIES
    POSITION_INDEPENDENT_CODE ON)
target_include_directories(vulformer_transformer_description_objects PRIVATE
    "${CMAKE_SOURCE_DIR}/src/libvulformer")
target_link_libraries(vulformer_transformer_description_objects PRIVATE
    vulformer_checked vulformer_execution_protocol vulformer_model_weight
    vulformer_gguf_model vulformer_tensor nlohmann_json::nlohmann_json)
add_library(vulformer_transformer_description STATIC
    $<TARGET_OBJECTS:vulformer_transformer_description_objects>)
target_include_directories(vulformer_transformer_description PUBLIC
    "${CMAKE_SOURCE_DIR}/src/libvulformer")
target_link_libraries(vulformer_transformer_description PUBLIC
    nlohmann_json::nlohmann_json)
target_link_libraries(vulformer_transformer_description PRIVATE
    vulformer_checked vulformer_execution_protocol vulformer_model_weight
    vulformer_gguf_model vulformer_tensor vulformer_model_instance_authority)

add_library(vulformer_paged_transformer_common_objects OBJECT
    paged_transformer_service_limits.cpp
    cpu_float32_dense_ffn.cpp
    cpu_float32_dense_self_attention.cpp
    paged_transformer_operation_executors.cpp
    transformer_vulkan_backend.cpp
    transformer_decode_workspace.cpp
    transformer_routed_workspace.cpp)
if(VULFORMER_ENABLE_VULKAN)
    target_sources(vulformer_paged_transformer_common_objects PRIVATE
        transformer_ordinary_arguments.cpp
        transformer_vulkan_service_allocation.cpp
        transformer_vulkan_recurrent_storage.cpp
        transformer_cohort_row_plan.cpp
        local_prepared_vulkan_weight_group.cpp)
    target_sources(vulformer_paged_transformer_common_objects PRIVATE
        local_vulkan_request_resource_group.cpp)
    target_sources(vulformer_paged_transformer_common_objects PRIVATE
        local_vulkan_construction_group.cpp)
    target_sources(vulformer_paged_transformer_common_objects PRIVATE
        local_host_staged_activation_transfer.cpp)
    target_sources(vulformer_paged_transformer_common_objects PRIVATE
        local_routed_expert_exchange.cpp)
endif()
vulformer_configure_architecture_target(
    vulformer_paged_transformer_common_objects)
target_compile_definitions(vulformer_paged_transformer_common_objects PRIVATE
    VULFORMER_VULKAN_SUBMITTED_WAVE_WINDOW=${VULFORMER_VULKAN_SUBMITTED_WAVE_WINDOW})
target_link_libraries(vulformer_paged_transformer_common_objects PRIVATE
    vulformer_dense_transformer_capacity_objects
    vulformer_dense_transformer_semantic_objects
    vulformer_transformer_vulkan_profile_objects
    vulformer_operation_driver_contract_objects
    vulformer_architecture_semantics
    vulformer_checked
    vulformer_cpu_provider
    vulformer_diagnostic_timing
    vulformer_execution_protocol
    vulformer_gguf_model
    vulformer_hf_model
    vulformer_identity
    vulformer_model_instance
    vulformer_physical_operation
    vulformer_request_progression
    vulformer_service_runtime
    vulformer_tensor
    vulformer_vulkan_provider
    tlfloat
    Threads::Threads)
if(VULFORMER_ENABLE_VULKAN)
    target_link_libraries(vulformer_paged_transformer_common_objects PRIVATE
        Vulkan::Vulkan)
    add_dependencies(vulformer_paged_transformer_common_objects
        vulformer_vulkan_shaders)
endif()

add_library(vulformer_dense_transformer_model_objects OBJECT
    dense_transformer_execution_model.cpp)
vulformer_configure_architecture_target(
    vulformer_dense_transformer_model_objects)
target_link_libraries(vulformer_dense_transformer_model_objects PRIVATE
    vulformer_transformer_description
    vulformer_checked
    vulformer_cpu_provider
    vulformer_execution_protocol
    vulformer_gguf_model
    vulformer_hf_model
    vulformer_model_instance
    vulformer_tensor
    tlfloat
    Threads::Threads)

add_library(vulformer_dense_transformer_capacity_objects OBJECT
    dense_transformer_capacity.cpp
    transformer_mla_cpu_workspace.cpp
    transformer_gated_delta_workspace.cpp)
vulformer_configure_architecture_target(
    vulformer_dense_transformer_capacity_objects)
target_link_libraries(vulformer_dense_transformer_capacity_objects PRIVATE
    vulformer_dense_transformer_model_objects
    vulformer_checked
    vulformer_cpu_provider)

add_library(vulformer_dense_transformer_semantic_objects OBJECT
    dense_transformer_semantic_plan.cpp
    transformer_recurrent_state.cpp)
vulformer_configure_architecture_target(
    vulformer_dense_transformer_semantic_objects)
target_link_libraries(vulformer_dense_transformer_semantic_objects PRIVATE
    vulformer_dense_transformer_capacity_objects
    vulformer_dense_transformer_model_objects
    vulformer_architecture_semantics
    vulformer_cpu_provider
    vulformer_execution_protocol
    vulformer_request_progression
    vulformer_tensor)

add_library(vulformer_dense_transformer_physical_objects OBJECT
    dense_transformer_physical_lowering.cpp
    dense_transformer_forward.cpp)
vulformer_configure_architecture_target(
    vulformer_dense_transformer_physical_objects)
target_link_libraries(vulformer_dense_transformer_physical_objects PRIVATE
    vulformer_dense_transformer_capacity_objects
    vulformer_dense_transformer_model_objects
    vulformer_dense_transformer_semantic_objects
    vulformer_paged_transformer_common_objects
    vulformer_cpu_provider
    vulformer_execution_protocol
    vulformer_physical_operation
    vulformer_request_progression
    vulformer_scheduler
    vulformer_vulkan_provider
    Threads::Threads)

add_library(vulformer_paged_transformer_service_objects OBJECT
    paged_transformer_multi_request_service.cpp
    qwen4_mtp_request.cpp)
vulformer_configure_architecture_target(
    vulformer_paged_transformer_service_objects)
target_link_libraries(vulformer_paged_transformer_service_objects PRIVATE
    vulformer_dense_transformer_capacity_objects
    vulformer_dense_transformer_model_objects
    vulformer_dense_transformer_physical_objects
    vulformer_dense_transformer_semantic_objects
    vulformer_paged_transformer_common_objects
    vulformer_architecture_semantics
    vulformer_checked
    vulformer_cpu_provider
    vulformer_execution_protocol
    vulformer_request_progression
    vulformer_scheduler
    vulformer_service_runtime
    vulformer_vulkan_provider
    Threads::Threads)
if(VULFORMER_ENABLE_VULKAN)
    foreach(target IN ITEMS
            vulformer_dense_transformer_physical_objects
            vulformer_paged_transformer_service_objects)
        target_link_libraries(${target} PRIVATE Vulkan::Vulkan)
        add_dependencies(${target} vulformer_vulkan_shaders)
    endforeach()
endif()

add_library(vulformer_transformer_vulkan_profile_objects OBJECT
    transformer_vulkan_execution_profile.cpp
    transformer_converted_input_requirements.cpp
    transformer_attention_bridge_requirements.cpp
    transformer_slot_auxiliary_layout.cpp
    transformer_decode_workspace_layout.cpp
    transformer_mla_projection.cpp)
vulformer_configure_architecture_target(
    vulformer_transformer_vulkan_profile_objects)
target_link_libraries(vulformer_transformer_vulkan_profile_objects PRIVATE
    vulformer_transformer_description
    vulformer_model_weight
    vulformer_operation_driver_contract_objects
    vulformer_checked
    vulformer_cpu_provider
    vulformer_diagnostic_timing
    vulformer_execution_protocol
    vulformer_gguf_model
    vulformer_identity
    vulformer_model_instance
    vulformer_physical_operation
    vulformer_tensor
    vulformer_vulkan_provider
    tlfloat
    Threads::Threads)
if(VULFORMER_ENABLE_VULKAN)
    target_link_libraries(vulformer_transformer_vulkan_profile_objects PRIVATE
        Vulkan::Vulkan)
    add_dependencies(vulformer_transformer_vulkan_profile_objects
        vulformer_vulkan_shaders)
endif()

# Private link-closed companion for direct profile consumers. The archive
# reuses the canonical objects and is neither installed nor exported.
add_library(vulformer_transformer_vulkan_profile STATIC
    $<TARGET_OBJECTS:vulformer_transformer_vulkan_profile_objects>)
target_include_directories(vulformer_transformer_vulkan_profile PUBLIC
    "${CMAKE_SOURCE_DIR}/src/libvulformer"
    "${CMAKE_SOURCE_DIR}/external/tlfloat/src/include"
    "${CMAKE_BINARY_DIR}/external/tlfloat/include"
    "${CMAKE_SOURCE_DIR}/external/nlohmann-json/include")
target_link_libraries(vulformer_transformer_vulkan_profile PRIVATE
    vulformer_physical_operation
    vulformer_vulkan_provider
    vulformer_transformer_description
    vulformer_model_weight
    vulformer_checked
    vulformer_cpu_provider
    vulformer_execution_protocol
    vulformer_gguf_model
    vulformer_gemm_backend
    vulformer_model_instance
    vulformer_model_instance_authority
    vulformer_tensor
    tlfloat
    Threads::Threads)
if(VULFORMER_ENABLE_VULKAN)
    target_compile_definitions(vulformer_transformer_vulkan_profile PUBLIC
        VULFORMER_ENABLE_VULKAN)
    target_include_directories(vulformer_transformer_vulkan_profile PRIVATE
        ${Vulkan_INCLUDE_DIRS})
    target_link_libraries(vulformer_transformer_vulkan_profile PRIVATE
        Vulkan::Vulkan)
endif()

vulformer_register_architecture_role(vulformer_paged_transformer_common_objects
    common paged-transformer)
vulformer_register_architecture_role(vulformer_dense_transformer_model_objects
    common dense-model)
vulformer_register_architecture_role(vulformer_dense_transformer_capacity_objects
    common dense-capacity)
vulformer_register_architecture_role(vulformer_dense_transformer_semantic_objects
    common semantic-provider-preparation)
vulformer_register_architecture_role(vulformer_dense_transformer_physical_objects
    common dense-physical)
vulformer_register_architecture_role(vulformer_paged_transformer_service_objects
    common paged-service)
vulformer_register_architecture_role(vulformer_transformer_vulkan_profile_objects
    common provider-profile)

# Explicit model/provider adaptation is above both immutable descriptions.
# Neither the semantic model nor the neutral source owner depends on this target.
add_library(vulformer_transformer_vulkan_model_adapter_objects OBJECT
    dense_transformer_vulkan_adapter.cpp)
vulformer_configure_architecture_target(
    vulformer_transformer_vulkan_model_adapter_objects)
target_link_libraries(vulformer_transformer_vulkan_model_adapter_objects PRIVATE
    vulformer_dense_transformer_model_objects
    vulformer_transformer_vulkan_profile_objects)
vulformer_register_architecture_role(
    vulformer_transformer_description_objects common model-description)
vulformer_register_architecture_role(
    vulformer_transformer_vulkan_model_adapter_objects common provider-adapter)

add_subdirectory(routed_gguf)

# Provider-independent metadata owner: use the production header without the
# aggregate engine or a Vulkan runtime. Registered in CPU and Vulkan builds.

if(VULFORMER_DEVELOPMENT_BUILD)
    include("${CMAKE_CURRENT_SOURCE_DIR}/tester/Tests.cmake")
endif()
