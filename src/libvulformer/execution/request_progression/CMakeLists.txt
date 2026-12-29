add_library(vulformer_request_progression_objects OBJECT
    model_execution_unit_sequence.cpp
    model_execution_unit_controller.cpp
    model_execution_request_controller.cpp
    model_execution_request_runtime_controller.cpp)
set_target_properties(vulformer_request_progression_objects PROPERTIES
    POSITION_INDEPENDENT_CODE ON)
target_include_directories(vulformer_request_progression_objects PRIVATE
    "${CMAKE_SOURCE_DIR}/src/libvulformer")
target_link_libraries(vulformer_request_progression_objects PRIVATE
    vulformer_diagnostic_timing
    vulformer_restricted_coroutine
    vulformer_checked)

# Private link-closed companion for direct E02 consumers. It is not installed
# or exported; final archives aggregate the OBJECT owner directly.
add_library(vulformer_request_progression STATIC
    $<TARGET_OBJECTS:vulformer_request_progression_objects>)
target_include_directories(vulformer_request_progression PUBLIC
    "${CMAKE_SOURCE_DIR}/src/libvulformer")
target_link_libraries(vulformer_request_progression PRIVATE
    vulformer_diagnostic_timing
    vulformer_restricted_coroutine
    vulformer_checked
    vulformer_tensor)

if(VULFORMER_DEVELOPMENT_BUILD)
    include("${CMAKE_CURRENT_SOURCE_DIR}/tester/Tests.cmake")
endif()
