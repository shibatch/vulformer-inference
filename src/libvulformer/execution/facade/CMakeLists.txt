add_library(vulformer_execution_facade_objects OBJECT
    production_engine_facade.cpp)
set_target_properties(vulformer_execution_facade_objects PROPERTIES
    POSITION_INDEPENDENT_CODE ON)
target_include_directories(vulformer_execution_facade_objects PRIVATE
    "${CMAKE_SOURCE_DIR}/include"
    "${CMAKE_SOURCE_DIR}/src/libvulformer"
    "${CMAKE_SOURCE_DIR}/external/tlfloat/src/include"
    "${CMAKE_BINARY_DIR}/external/tlfloat/include"
    "${CMAKE_SOURCE_DIR}/external/nlohmann-json/include"
    "${CMAKE_BINARY_DIR}/gen_include")
target_link_libraries(vulformer_execution_facade_objects PRIVATE
    vulformer_architecture_semantics
    vulformer_diagnostic_timing
    vulformer_service_runtime
    Threads::Threads)
if(VULFORMER_ENABLE_VULKAN)
    target_compile_definitions(vulformer_execution_facade_objects PRIVATE
        VULFORMER_ENABLE_VULKAN)
    target_include_directories(vulformer_execution_facade_objects PRIVATE
        ${Vulkan_INCLUDE_DIRS})
    target_link_libraries(vulformer_execution_facade_objects PRIVATE
        Vulkan::Vulkan)
endif()
