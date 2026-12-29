add_library(vulformer_service_runtime_objects OBJECT
    decode_route_trace.cpp
    retained_continuation.cpp
    quiescent_service_gate.cpp
    bounded_service_coordinator.cpp
    bounded_service_mailbox.cpp)
set_target_properties(vulformer_service_runtime_objects PROPERTIES
    POSITION_INDEPENDENT_CODE ON)
target_include_directories(vulformer_service_runtime_objects PRIVATE
    ${CMAKE_SOURCE_DIR}/src/libvulformer)
target_link_libraries(vulformer_service_runtime_objects PRIVATE
    Threads::Threads
    vulformer_cpu_provider)

add_library(vulformer_service_runtime STATIC
    $<TARGET_OBJECTS:vulformer_service_runtime_objects>)
target_include_directories(vulformer_service_runtime PUBLIC
    ${CMAKE_SOURCE_DIR}/src/libvulformer)
target_link_libraries(vulformer_service_runtime PRIVATE
    Threads::Threads
    vulformer_cpu_provider)

if(VULFORMER_DEVELOPMENT_BUILD)
    include("${CMAKE_CURRENT_SOURCE_DIR}/tester/Tests.cmake")
endif()
