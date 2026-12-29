add_library(vulformer_bytes_objects OBJECT byte_range.cpp host_memory.cpp little_endian.cpp)
set_target_properties(vulformer_bytes_objects PROPERTIES
    POSITION_INDEPENDENT_CODE ON)
target_include_directories(vulformer_bytes_objects PRIVATE
    "${CMAKE_SOURCE_DIR}/src/libvulformer")
target_link_libraries(vulformer_bytes_objects PRIVATE vulformer_checked)

add_library(vulformer_bytes STATIC
    $<TARGET_OBJECTS:vulformer_bytes_objects>)
target_include_directories(vulformer_bytes PUBLIC
    "${CMAKE_SOURCE_DIR}/src/libvulformer")
target_link_libraries(vulformer_bytes PRIVATE vulformer_checked)

if(VULFORMER_DEVELOPMENT_BUILD)
    include("${CMAKE_CURRENT_SOURCE_DIR}/tester/Tests.cmake")
endif()
