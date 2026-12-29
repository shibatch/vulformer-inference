add_library(vulformer_hf_model_objects OBJECT
    hf_model.cpp
    hf_config_utils.cpp
    hf_encoding_plan.cpp
    hf_tokenizer.cpp)
set_target_properties(vulformer_hf_model_objects PROPERTIES
    POSITION_INDEPENDENT_CODE ON)
target_compile_features(vulformer_hf_model_objects PUBLIC cxx_std_20)
target_include_directories(vulformer_hf_model_objects PRIVATE
    "${CMAKE_SOURCE_DIR}/include"
    "${CMAKE_SOURCE_DIR}/src/libvulformer"
    "${CMAKE_SOURCE_DIR}/external/tlfloat/src/include"
    "${CMAKE_BINARY_DIR}/external/tlfloat/include"
    "${CMAKE_SOURCE_DIR}/external/nlohmann-json/include")
target_link_libraries(vulformer_hf_model_objects PRIVATE
    vulformer_checked
    vulformer_digest
    vulformer_file_io
    vulformer_identity
    vulformer_safetensors
    vulformer_tokenizer_common
    vulformer_utf8
    nlohmann_json::nlohmann_json
    tlfloat)
if(VULFORMER_ENABLE_COVERAGE)
    target_compile_options(vulformer_hf_model_objects PRIVATE
        ${VULFORMER_COVERAGE_COMPILE_OPTIONS})
endif()

add_library(vulformer_hf_model STATIC
    $<TARGET_OBJECTS:vulformer_hf_model_objects>)
target_compile_features(vulformer_hf_model PUBLIC cxx_std_20)
target_include_directories(vulformer_hf_model PUBLIC
    "${CMAKE_SOURCE_DIR}/src/libvulformer")
target_link_libraries(vulformer_hf_model
    PUBLIC nlohmann_json::nlohmann_json
    PRIVATE
    vulformer_checked
    vulformer_digest
    vulformer_file_io
    vulformer_identity
    vulformer_safetensors
    vulformer_tokenizer_common
    vulformer_utf8
    tlfloat)

if(VULFORMER_DEVELOPMENT_BUILD)
    include("${CMAKE_CURRENT_SOURCE_DIR}/tester/Tests.cmake")
endif()
