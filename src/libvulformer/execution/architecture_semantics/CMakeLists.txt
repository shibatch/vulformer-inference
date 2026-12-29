add_library(vulformer_architecture_semantics_objects OBJECT
    prepared_architecture_semantic_program.cpp)
set_target_properties(vulformer_architecture_semantics_objects PROPERTIES
    POSITION_INDEPENDENT_CODE ON)
target_include_directories(vulformer_architecture_semantics_objects PRIVATE
    ${CMAKE_SOURCE_DIR}/src/libvulformer)
target_link_libraries(vulformer_architecture_semantics_objects PRIVATE
    vulformer_diagnostic_timing
    vulformer_request_progression)

add_library(vulformer_architecture_semantics STATIC
    $<TARGET_OBJECTS:vulformer_architecture_semantics_objects>)
target_include_directories(vulformer_architecture_semantics PUBLIC
    ${CMAKE_SOURCE_DIR}/src/libvulformer)
target_link_libraries(vulformer_architecture_semantics PRIVATE
    vulformer_diagnostic_timing
    vulformer_request_progression)

if(VULFORMER_DEVELOPMENT_BUILD)
    include("${CMAKE_CURRENT_SOURCE_DIR}/tester/Tests.cmake")
endif()
