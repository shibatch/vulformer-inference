add_library(vulformer_safetensors_objects OBJECT safetensors.cpp)
set_target_properties(vulformer_safetensors_objects PROPERTIES
    POSITION_INDEPENDENT_CODE ON)
target_compile_features(vulformer_safetensors_objects PUBLIC cxx_std_20)
target_include_directories(vulformer_safetensors_objects PRIVATE
    "${CMAKE_SOURCE_DIR}/src/libvulformer"
    "${CMAKE_SOURCE_DIR}/external/nlohmann-json/include")
target_link_libraries(vulformer_safetensors_objects PRIVATE
    vulformer_checked vulformer_bytes vulformer_json nlohmann_json::nlohmann_json)
if(VULFORMER_ENABLE_COVERAGE)
    target_compile_options(vulformer_safetensors_objects PRIVATE
        ${VULFORMER_COVERAGE_COMPILE_OPTIONS})
endif()

add_library(vulformer_safetensors STATIC
    $<TARGET_OBJECTS:vulformer_safetensors_objects>)
target_compile_features(vulformer_safetensors PUBLIC cxx_std_20)
target_include_directories(vulformer_safetensors PUBLIC
    "${CMAKE_SOURCE_DIR}/src/libvulformer")
target_link_libraries(vulformer_safetensors
    PUBLIC nlohmann_json::nlohmann_json
    PRIVATE vulformer_checked vulformer_bytes vulformer_json)

if(VULFORMER_DEVELOPMENT_BUILD)
    include("${CMAKE_CURRENT_SOURCE_DIR}/tester/Tests.cmake")
endif()
