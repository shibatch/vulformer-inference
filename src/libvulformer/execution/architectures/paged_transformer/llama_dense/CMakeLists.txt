add_library(vulformer_llama_dense_architecture_objects OBJECT
    llama_dense_model_package.cpp
    llama_hf_adapter.cpp
    llama_dense_vulkan_profile_adapter.cpp)
vulformer_configure_architecture_target(
    vulformer_llama_dense_architecture_objects)
target_link_libraries(vulformer_llama_dense_architecture_objects PRIVATE
    vulformer_transformer_vulkan_model_adapter_objects
    vulformer_dense_transformer_model_objects
    vulformer_checked
    vulformer_gguf_model
    vulformer_hf_model
    nlohmann_json::nlohmann_json)

# Private link-closed companion for direct family-boundary tests. It reuses
# canonical objects, is not installed/exported, and has no peer-family edge.
add_library(vulformer_llama_dense_architecture_companion STATIC
    $<TARGET_OBJECTS:vulformer_llama_dense_architecture_objects>
    $<TARGET_OBJECTS:vulformer_paged_transformer_common_objects>
    $<TARGET_OBJECTS:vulformer_dense_transformer_model_objects>
    $<TARGET_OBJECTS:vulformer_dense_transformer_capacity_objects>
    $<TARGET_OBJECTS:vulformer_dense_transformer_semantic_objects>
    $<TARGET_OBJECTS:vulformer_dense_transformer_physical_objects>
    $<TARGET_OBJECTS:vulformer_paged_transformer_service_objects>
    $<TARGET_OBJECTS:vulformer_transformer_vulkan_model_adapter_objects>
    $<TARGET_OBJECTS:vulformer_transformer_vulkan_profile_objects>
    $<TARGET_OBJECTS:vulformer_operation_driver_contract_objects>)
target_include_directories(vulformer_llama_dense_architecture_companion PUBLIC
    "${CMAKE_SOURCE_DIR}/include"
    "${CMAKE_SOURCE_DIR}/src/libvulformer"
    "${CMAKE_SOURCE_DIR}/external/tlfloat/src/include"
    "${CMAKE_BINARY_DIR}/external/tlfloat/include"
    "${CMAKE_SOURCE_DIR}/external/nlohmann-json/include")
target_link_libraries(vulformer_llama_dense_architecture_companion PRIVATE
    vulformer_transformer_description
    vulformer_architecture_semantics
    vulformer_checked
    vulformer_cpu_provider
    vulformer_diagnostic_timing
    vulformer_execution_protocol
    vulformer_gemm_backend
    vulformer_gguf_model
    vulformer_hf_model
    vulformer_identity
    vulformer_model_instance
    vulformer_model_instance_authority
    vulformer_physical_operation
    vulformer_request_progression
    vulformer_service_runtime
    vulformer_tensor
    vulformer_vulkan_provider
    nlohmann_json::nlohmann_json
    tlfloat
    Threads::Threads)
if(VULFORMER_ENABLE_VULKAN)
    target_link_libraries(vulformer_llama_dense_architecture_companion PRIVATE
        vulformer_vulkan_runtime_companion)
endif()

vulformer_register_architecture_role(vulformer_llama_dense_architecture_objects
    llama-dense package-adapter)
vulformer_register_architecture_family(llama-dense TARGETS
    vulformer_llama_dense_architecture_objects
    vulformer_dense_transformer_semantic_objects
    vulformer_dense_transformer_physical_objects
    vulformer_paged_transformer_service_objects)

get_target_property(VULFORMER_LLAMA_DENSE_DIRECT_DEPENDENCIES
    vulformer_llama_dense_architecture_objects LINK_LIBRARIES)
if("vulformer_smollm3_architecture_objects" IN_LIST
        VULFORMER_LLAMA_DENSE_DIRECT_DEPENDENCIES OR
   NOT "vulformer_dense_transformer_model_objects" IN_LIST
        VULFORMER_LLAMA_DENSE_DIRECT_DEPENDENCIES)
    message(FATAL_ERROR
        "Llama dense target must use the neutral dense-Transformer model owner without a SmolLM3 dependency")
endif()
