add_library(vulformer_digest_objects OBJECT sha256.cpp)
set_target_properties(vulformer_digest_objects PROPERTIES
    POSITION_INDEPENDENT_CODE ON)
target_include_directories(vulformer_digest_objects PRIVATE
    "${CMAKE_SOURCE_DIR}/src/libvulformer"
    "${CMAKE_SOURCE_DIR}/external/tlfloat/src/include")

add_library(vulformer_digest STATIC
    $<TARGET_OBJECTS:vulformer_digest_objects>)
target_include_directories(vulformer_digest PUBLIC
    "${CMAKE_SOURCE_DIR}/src/libvulformer")

if(VULFORMER_DEVELOPMENT_BUILD)
    include("${CMAKE_CURRENT_SOURCE_DIR}/tester/Tests.cmake")
endif()
