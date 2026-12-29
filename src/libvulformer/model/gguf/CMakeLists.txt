add_library(vulformer_gguf_model_objects OBJECT
    gguf_encoding_plan.cpp
    gguf_tokenizer.cpp
    packed_gguf_model_package.cpp)
set_target_properties(vulformer_gguf_model_objects PROPERTIES
    POSITION_INDEPENDENT_CODE ON)
target_compile_features(vulformer_gguf_model_objects PUBLIC cxx_std_20)
target_include_directories(vulformer_gguf_model_objects PRIVATE
    "${CMAKE_SOURCE_DIR}/src/libvulformer")
target_link_libraries(vulformer_gguf_model_objects PRIVATE
    vulformer_checked vulformer_bytes vulformer_digest vulformer_file_io
    vulformer_gguf_format vulformer_identity vulformer_tokenizer_common
    vulformer_rotary_model vulformer_four_bit_import
    vulformer_cpu_execution_runtime
    vulformer_utf8)
if(VULFORMER_ENABLE_COVERAGE)
    target_compile_options(vulformer_gguf_model_objects PRIVATE
        ${VULFORMER_COVERAGE_COMPILE_OPTIONS})
endif()

add_library(vulformer_gguf_model STATIC
    $<TARGET_OBJECTS:vulformer_gguf_model_objects>)
target_compile_features(vulformer_gguf_model PUBLIC cxx_std_20)
target_include_directories(vulformer_gguf_model PUBLIC
    "${CMAKE_SOURCE_DIR}/src/libvulformer")
target_link_libraries(vulformer_gguf_model
    PUBLIC vulformer_bytes
    PRIVATE vulformer_checked vulformer_digest vulformer_file_io
            vulformer_gguf_format vulformer_identity vulformer_tokenizer_common
            vulformer_rotary_model vulformer_four_bit_import
            vulformer_cpu_execution_runtime
            vulformer_utf8)

if(VULFORMER_DEVELOPMENT_BUILD)
    include("${CMAKE_CURRENT_SOURCE_DIR}/tester/Tests.cmake")
endif()
