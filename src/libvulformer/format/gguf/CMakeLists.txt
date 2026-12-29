add_library(vulformer_gguf_format_objects OBJECT gguf_document.cpp gguf_document_set.cpp)
set_target_properties(vulformer_gguf_format_objects PROPERTIES
    POSITION_INDEPENDENT_CODE ON)
target_compile_features(vulformer_gguf_format_objects PUBLIC cxx_std_20)
target_include_directories(vulformer_gguf_format_objects PRIVATE
    "${CMAKE_SOURCE_DIR}/src/libvulformer")
target_link_libraries(vulformer_gguf_format_objects PRIVATE
    vulformer_checked vulformer_bytes vulformer_file_io)
if(VULFORMER_ENABLE_COVERAGE)
    target_compile_options(vulformer_gguf_format_objects PRIVATE
        ${VULFORMER_COVERAGE_COMPILE_OPTIONS})
endif()

add_library(vulformer_gguf_format STATIC
    $<TARGET_OBJECTS:vulformer_gguf_format_objects>)
target_compile_features(vulformer_gguf_format PUBLIC cxx_std_20)
target_include_directories(vulformer_gguf_format PUBLIC
    "${CMAKE_SOURCE_DIR}/src/libvulformer")
target_link_libraries(vulformer_gguf_format
    PUBLIC vulformer_bytes
    PRIVATE vulformer_checked vulformer_file_io)

if(VULFORMER_DEVELOPMENT_BUILD)
    include("${CMAKE_CURRENT_SOURCE_DIR}/tester/Tests.cmake")
endif()
