add_library(vulformer_gpt_oss_model_objects OBJECT
    gpt_oss_mxfp4_packed_model_package.cpp
    gpt_oss_gguf_mxfp4_layout.cpp)
set_target_properties(vulformer_gpt_oss_model_objects PROPERTIES
    POSITION_INDEPENDENT_CODE ON)
target_compile_features(vulformer_gpt_oss_model_objects PUBLIC cxx_std_20)
target_include_directories(vulformer_gpt_oss_model_objects PRIVATE
    "${CMAKE_SOURCE_DIR}/include"
    "${CMAKE_SOURCE_DIR}/src/libvulformer"
    "${CMAKE_SOURCE_DIR}/external/tlfloat/src/include"
    "${CMAKE_BINARY_DIR}/external/tlfloat/include"
    "${CMAKE_SOURCE_DIR}/external/nlohmann-json/include")
target_link_libraries(vulformer_gpt_oss_model_objects PRIVATE
    vulformer_checked
    vulformer_bytes
    vulformer_file_io
    vulformer_digest
    vulformer_identity
    vulformer_safetensors
    vulformer_gguf_model
    vulformer_mxfp4_representation
    nlohmann_json::nlohmann_json
    tlfloat
    Threads::Threads)
if(VULFORMER_ENABLE_COVERAGE)
    target_compile_options(vulformer_gpt_oss_model_objects PRIVATE
        ${VULFORMER_COVERAGE_COMPILE_OPTIONS})
endif()

add_library(vulformer_gpt_oss_model STATIC
    $<TARGET_OBJECTS:vulformer_gpt_oss_model_objects>)
target_compile_features(vulformer_gpt_oss_model PUBLIC cxx_std_20)
target_include_directories(vulformer_gpt_oss_model PUBLIC
    "${CMAKE_SOURCE_DIR}/src/libvulformer")
target_link_libraries(vulformer_gpt_oss_model
    PUBLIC vulformer_safetensors vulformer_mxfp4_representation
    PRIVATE
    vulformer_checked
    vulformer_bytes
    vulformer_file_io
    vulformer_gguf_model
    vulformer_digest
    vulformer_identity
    nlohmann_json::nlohmann_json
    tlfloat
    Threads::Threads)

if(VULFORMER_DEVELOPMENT_BUILD)
    include("${CMAKE_CURRENT_SOURCE_DIR}/tester/Tests.cmake")
endif()
