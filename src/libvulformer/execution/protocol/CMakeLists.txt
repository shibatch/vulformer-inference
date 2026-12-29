add_library(vulformer_execution_protocol_objects OBJECT
    activation_storage_mapping.cpp
    model_execution_protocol.cpp
    model_execution_tensor_binding.cpp)
set_target_properties(vulformer_execution_protocol_objects PROPERTIES
    POSITION_INDEPENDENT_CODE ON)
target_include_directories(vulformer_execution_protocol_objects PRIVATE
    "${CMAKE_SOURCE_DIR}/src/libvulformer")

# Private link-closed companion for direct protocol consumers. It is neither
# installed nor exported.
add_library(vulformer_execution_protocol STATIC
    $<TARGET_OBJECTS:vulformer_execution_protocol_objects>)
target_include_directories(vulformer_execution_protocol PUBLIC
    "${CMAKE_SOURCE_DIR}/src/libvulformer")

if(VULFORMER_DEVELOPMENT_BUILD)
    include("${CMAKE_CURRENT_SOURCE_DIR}/tester/Tests.cmake")
endif()
