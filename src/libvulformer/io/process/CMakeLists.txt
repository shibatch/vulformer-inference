# Native child I/O is linked by the reference host, not inference libraries.
add_library(vulformer_process_io STATIC process_capture.cpp)
set_target_properties(vulformer_process_io PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(vulformer_process_io PUBLIC "${CMAKE_SOURCE_DIR}/src/libvulformer")
target_link_libraries(vulformer_process_io PRIVATE Threads::Threads vulformer_checked)
