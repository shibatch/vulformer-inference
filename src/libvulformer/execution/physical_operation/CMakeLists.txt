add_library(vulformer_physical_operation_objects OBJECT
    physical_gemm_operation.cpp
    vulkan_compute_profile.cpp
    compiled_program_contract.cpp
    compiled_program_completion.cpp
    provider_readiness.cpp)
set_target_properties(vulformer_physical_operation_objects PROPERTIES
    POSITION_INDEPENDENT_CODE ON)
target_include_directories(vulformer_physical_operation_objects PRIVATE
    "${CMAKE_SOURCE_DIR}/src/libvulformer")
target_link_libraries(vulformer_physical_operation_objects PRIVATE
    vulformer_checked
    vulformer_execution_protocol
    vulformer_diagnostic_timing
    Threads::Threads)

add_library(vulformer_physical_operation STATIC
    $<TARGET_OBJECTS:vulformer_physical_operation_objects>)
target_include_directories(vulformer_physical_operation PUBLIC
    "${CMAKE_SOURCE_DIR}/src/libvulformer")
target_link_libraries(vulformer_physical_operation PRIVATE
    vulformer_checked
    vulformer_execution_protocol
    vulformer_diagnostic_timing
    vulformer_tensor
    Threads::Threads)
