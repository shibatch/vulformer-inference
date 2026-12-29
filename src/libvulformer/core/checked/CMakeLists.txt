add_library(vulformer_checked_objects OBJECT checked.cpp)
set_target_properties(vulformer_checked_objects PROPERTIES
    POSITION_INDEPENDENT_CODE ON)
target_include_directories(vulformer_checked_objects PRIVATE
    "${CMAKE_SOURCE_DIR}/src/libvulformer")

add_library(vulformer_checked STATIC
    $<TARGET_OBJECTS:vulformer_checked_objects>)
target_include_directories(vulformer_checked PUBLIC
    "${CMAKE_SOURCE_DIR}/src/libvulformer")

if(VULFORMER_DEVELOPMENT_BUILD)
    include("${CMAKE_CURRENT_SOURCE_DIR}/tester/Tests.cmake")
endif()
