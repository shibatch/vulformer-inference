add_library(vulformer_identity_objects OBJECT stable_identity.cpp)
set_target_properties(vulformer_identity_objects PROPERTIES
    POSITION_INDEPENDENT_CODE ON)
target_include_directories(vulformer_identity_objects PRIVATE
    "${CMAKE_SOURCE_DIR}/src/libvulformer")
target_link_libraries(vulformer_identity_objects PRIVATE
    vulformer_checked vulformer_bytes vulformer_digest)

add_library(vulformer_identity STATIC
    $<TARGET_OBJECTS:vulformer_identity_objects>)
target_include_directories(vulformer_identity PUBLIC
    "${CMAKE_SOURCE_DIR}/src/libvulformer")
target_link_libraries(vulformer_identity PRIVATE
    vulformer_checked vulformer_bytes vulformer_digest)

if(VULFORMER_DEVELOPMENT_BUILD)
    include("${CMAKE_CURRENT_SOURCE_DIR}/tester/Tests.cmake")
endif()
