add_library(vulformer_cpu_execution_runtime_objects OBJECT
    cpu_execution_runtime.cpp)
set_target_properties(vulformer_cpu_execution_runtime_objects PROPERTIES
    POSITION_INDEPENDENT_CODE ON)
target_include_directories(vulformer_cpu_execution_runtime_objects PRIVATE
    "${CMAKE_SOURCE_DIR}/src/libvulformer")
target_link_libraries(vulformer_cpu_execution_runtime_objects PRIVATE
    vulformer_diagnostic_timing
    Threads::Threads)

add_library(vulformer_cpu_execution_runtime STATIC
    $<TARGET_OBJECTS:vulformer_cpu_execution_runtime_objects>)
target_include_directories(vulformer_cpu_execution_runtime PUBLIC
    "${CMAKE_SOURCE_DIR}/src/libvulformer")
target_link_libraries(vulformer_cpu_execution_runtime PRIVATE
    vulformer_diagnostic_timing
    Threads::Threads)

add_library(vulformer_cpu_provider_objects OBJECT
    cpu_activation_storage.cpp
    cpu_block32_int16.cpp
    cpu_block32_vnni.cpp
    cpu_expert_routes.cpp
    cpu_routed_workspace.cpp
    cpu_ple_workspace.cpp
    cpu_rotary.cpp
    cpu_gated_delta.cpp
    cpu_float32_dense_primitives.cpp
    cpu_float32_spatial.cpp
    cpu_float32_gemma4_ple.cpp
    cpu_float32_gemma4_ple_conditioning.cpp
    cpu_float32_paged_cached_attention.cpp
    cpu_packed_physical_gemm.cpp
    cpu_paged_cached_attention_runnables.cpp
    cpu_physical_batcher.cpp
    cpu_prepared_gemm_runnables.cpp
    cpu_provider_composition.cpp
    direct_mxfp4_cpu.cpp
    direct_packed_gguf_cpu.cpp
    four_bit_import_cpu.cpp
    gguf_weight_parameter_adapter.cpp
    transformer_weight_preparation.cpp
    prepared_mxfp4_physical_gemm.cpp)
set_target_properties(vulformer_cpu_provider_objects PROPERTIES
    POSITION_INDEPENDENT_CODE ON)
target_include_directories(vulformer_cpu_provider_objects PRIVATE
    "${CMAKE_SOURCE_DIR}/include"
    "${CMAKE_SOURCE_DIR}/src/libvulformer"
    "${CMAKE_SOURCE_DIR}/external/tlfloat/src/include"
    "${CMAKE_BINARY_DIR}/external/tlfloat/include"
    "${CMAKE_SOURCE_DIR}/external/nlohmann-json/include"
    "${CMAKE_BINARY_DIR}/gen_include")
target_link_libraries(vulformer_cpu_provider_objects PRIVATE
    vulformer_cpu_execution_runtime
    vulformer_diagnostic_timing
    vulformer_checked
    vulformer_execution_protocol
    vulformer_mxfp4_representation
    vulformer_four_bit_import
    vulformer_model_weight
    vulformer_gemm_backend
    vulformer_physical_operation
    Threads::Threads)
if(VULFORMER_ENABLE_VULKAN)
    target_compile_definitions(vulformer_cpu_provider_objects PRIVATE
        VULFORMER_ENABLE_VULKAN)
    target_include_directories(vulformer_cpu_provider_objects PRIVATE
        ${Vulkan_INCLUDE_DIRS})
    target_link_libraries(vulformer_cpu_provider_objects PRIVATE
        Vulkan::Vulkan)
endif()

# Private companion for direct E05 consumers. It is not installed or exported;
# final archives aggregate the canonical OBJECT owners directly.
add_library(vulformer_cpu_provider STATIC
    $<TARGET_OBJECTS:vulformer_cpu_provider_objects>)
target_include_directories(vulformer_cpu_provider PUBLIC
    "${CMAKE_SOURCE_DIR}/src/libvulformer"
    "${CMAKE_SOURCE_DIR}/external/tlfloat/src/include"
    "${CMAKE_BINARY_DIR}/external/tlfloat/include")
target_link_libraries(vulformer_cpu_provider PRIVATE
    vulformer_cpu_execution_runtime
    vulformer_diagnostic_timing
    vulformer_checked
    vulformer_execution_protocol
    vulformer_mxfp4_representation
    vulformer_four_bit_import
    vulformer_model_weight
    vulformer_gemm_backend
    vulformer_physical_operation
    vulformer_tensor
    tlfloat
    Threads::Threads)
if(VULFORMER_ENABLE_VULKAN)
    target_compile_definitions(vulformer_cpu_provider PUBLIC
        VULFORMER_ENABLE_VULKAN)
    target_include_directories(vulformer_cpu_provider PRIVATE
        ${Vulkan_INCLUDE_DIRS})
    target_link_libraries(vulformer_cpu_provider PRIVATE Vulkan::Vulkan)
endif()

if(VULFORMER_DEVELOPMENT_BUILD)
    include("${CMAKE_CURRENT_SOURCE_DIR}/tester/Tests.cmake")
endif()
