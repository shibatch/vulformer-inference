add_library(vulformer_file_io_objects OBJECT file_io.cpp)
set_target_properties(vulformer_file_io_objects PROPERTIES
    POSITION_INDEPENDENT_CODE ON)
target_include_directories(vulformer_file_io_objects PRIVATE
    "${CMAKE_SOURCE_DIR}/src/libvulformer")
target_link_libraries(vulformer_file_io_objects PRIVATE
    vulformer_bytes vulformer_checked)

add_library(vulformer_file_io STATIC
    $<TARGET_OBJECTS:vulformer_file_io_objects>)
target_include_directories(vulformer_file_io PUBLIC
    "${CMAKE_SOURCE_DIR}/src/libvulformer")
target_link_libraries(vulformer_file_io PRIVATE
    vulformer_bytes vulformer_checked)

if(VULFORMER_DEVELOPMENT_BUILD)
    include("${CMAKE_CURRENT_SOURCE_DIR}/tester/Tests.cmake")
endif()
