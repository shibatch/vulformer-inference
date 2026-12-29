add_library(vulformer_utf8_objects OBJECT utf8.cpp)
set_target_properties(vulformer_utf8_objects PROPERTIES
    POSITION_INDEPENDENT_CODE ON)
target_compile_features(vulformer_utf8_objects PUBLIC cxx_std_20)
target_include_directories(vulformer_utf8_objects PRIVATE
    "${CMAKE_SOURCE_DIR}/src/libvulformer")

add_library(vulformer_utf8 STATIC
    $<TARGET_OBJECTS:vulformer_utf8_objects>)
target_include_directories(vulformer_utf8 PUBLIC
    "${CMAKE_SOURCE_DIR}/src/libvulformer")
target_compile_features(vulformer_utf8 PUBLIC cxx_std_20)

if(VULFORMER_DEVELOPMENT_BUILD)
    include("${CMAKE_CURRENT_SOURCE_DIR}/tester/Tests.cmake")
endif()
