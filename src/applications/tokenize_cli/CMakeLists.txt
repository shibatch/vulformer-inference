add_executable(tokenize_cli tokenize_cli.cpp)
set_target_properties(tokenize_cli PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
target_include_directories(tokenize_cli PRIVATE
    "${CMAKE_SOURCE_DIR}/src/libvulformer"
    "${CMAKE_SOURCE_DIR}/external/tlfloat/src/include"
    "${CMAKE_BINARY_DIR}/external/tlfloat/include")
target_link_libraries(tokenize_cli PRIVATE
    vulformer
    m
    nlohmann_json::nlohmann_json
    tlfloat)

if(VULFORMER_DEVELOPMENT_BUILD)
    include("${CMAKE_CURRENT_SOURCE_DIR}/tester/Tests.cmake")
endif()
