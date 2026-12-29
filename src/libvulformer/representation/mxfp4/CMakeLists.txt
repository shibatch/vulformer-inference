add_library(vulformer_mxfp4_representation_objects OBJECT mxfp4.cpp)
set_target_properties(vulformer_mxfp4_representation_objects PROPERTIES
    POSITION_INDEPENDENT_CODE ON)
target_compile_features(vulformer_mxfp4_representation_objects PUBLIC
    cxx_std_20)
target_include_directories(vulformer_mxfp4_representation_objects PRIVATE
    "${CMAKE_SOURCE_DIR}/src/libvulformer")
target_link_libraries(vulformer_mxfp4_representation_objects PRIVATE
    vulformer_checked vulformer_bytes)
if(VULFORMER_ENABLE_COVERAGE)
    target_compile_options(vulformer_mxfp4_representation_objects PRIVATE
        ${VULFORMER_COVERAGE_COMPILE_OPTIONS})
endif()

add_library(vulformer_mxfp4_representation STATIC
    $<TARGET_OBJECTS:vulformer_mxfp4_representation_objects>)
target_compile_features(vulformer_mxfp4_representation PUBLIC cxx_std_20)
target_include_directories(vulformer_mxfp4_representation PUBLIC
    "${CMAKE_SOURCE_DIR}/src/libvulformer")
target_link_libraries(vulformer_mxfp4_representation
    PUBLIC vulformer_bytes
    PRIVATE vulformer_checked)

if(VULFORMER_DEVELOPMENT_BUILD)
    include("${CMAKE_CURRENT_SOURCE_DIR}/tester/Tests.cmake")
endif()
