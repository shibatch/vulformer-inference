add_library(vulformer_restricted_coroutine_objects OBJECT
    model_execution_task.cpp)
set_target_properties(vulformer_restricted_coroutine_objects PROPERTIES
    POSITION_INDEPENDENT_CODE ON)
target_include_directories(vulformer_restricted_coroutine_objects PRIVATE
    "${CMAKE_SOURCE_DIR}/src/libvulformer")
target_link_libraries(vulformer_restricted_coroutine_objects PRIVATE
    vulformer_execution_protocol)

# Private companion for direct restricted-coroutine tests. It deliberately
# contains the lower E00 objects; the task tester adds the canonical lower
# tensor companion without compiling any production source again.
add_library(vulformer_restricted_coroutine STATIC
    $<TARGET_OBJECTS:vulformer_restricted_coroutine_objects>
    $<TARGET_OBJECTS:vulformer_execution_protocol_objects>)
target_include_directories(vulformer_restricted_coroutine PUBLIC
    "${CMAKE_SOURCE_DIR}/src/libvulformer")

if(VULFORMER_DEVELOPMENT_BUILD)
    include("${CMAKE_CURRENT_SOURCE_DIR}/tester/Tests.cmake")
endif()
