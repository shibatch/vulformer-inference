add_library(vulformer_rotary_model_objects OBJECT yarn_frequencies.cpp power_frequencies.cpp)
set_target_properties(vulformer_rotary_model_objects PROPERTIES
    POSITION_INDEPENDENT_CODE ON)
target_include_directories(vulformer_rotary_model_objects PRIVATE
    "${CMAKE_SOURCE_DIR}/src/libvulformer")
add_library(vulformer_rotary_model STATIC
    $<TARGET_OBJECTS:vulformer_rotary_model_objects>)
target_include_directories(vulformer_rotary_model PUBLIC
    "${CMAKE_SOURCE_DIR}/src/libvulformer")
