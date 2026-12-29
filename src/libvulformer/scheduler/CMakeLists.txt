add_library(vulformer_scheduler_objects OBJECT
    ephemeral_device_microbatch.cpp
    kv_capacity_admission.cpp
    prefill_chunk_planner.cpp
    serving_token_reservation.cpp
    serving_scheduler_core.cpp)
set_target_properties(vulformer_scheduler_objects PROPERTIES
    POSITION_INDEPENDENT_CODE ON)
target_include_directories(vulformer_scheduler_objects PRIVATE
    "${CMAKE_SOURCE_DIR}/src/libvulformer")
target_link_libraries(vulformer_scheduler_objects PRIVATE
    vulformer_diagnostic_timing
    vulformer_checked
    vulformer_execution_protocol
    vulformer_request_progression
    Threads::Threads)

add_library(vulformer_scheduler STATIC
    $<TARGET_OBJECTS:vulformer_scheduler_objects>)
target_include_directories(vulformer_scheduler PUBLIC
    "${CMAKE_SOURCE_DIR}/src/libvulformer")
target_link_libraries(vulformer_scheduler PRIVATE
    vulformer_diagnostic_timing
    vulformer_checked
    vulformer_execution_protocol
    vulformer_tensor
    vulformer_request_progression
    Threads::Threads)
