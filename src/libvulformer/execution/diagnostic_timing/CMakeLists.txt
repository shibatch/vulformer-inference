add_library(vulformer_diagnostic_timing_objects OBJECT
    execution_diagnostic_timing.cpp)
set_target_properties(vulformer_diagnostic_timing_objects PROPERTIES
    POSITION_INDEPENDENT_CODE ON)
target_include_directories(vulformer_diagnostic_timing_objects PRIVATE
    "${CMAKE_SOURCE_DIR}/src/libvulformer")

add_library(vulformer_diagnostic_timing STATIC
    $<TARGET_OBJECTS:vulformer_diagnostic_timing_objects>)
target_include_directories(vulformer_diagnostic_timing PUBLIC
    "${CMAKE_SOURCE_DIR}/src/libvulformer")

if(VULFORMER_DEVELOPMENT_BUILD)
    include("${CMAKE_CURRENT_SOURCE_DIR}/tester/Tests.cmake")
endif()
