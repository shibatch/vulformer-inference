add_library(vulformer_cli_adapter STATIC
    inference_cli_application.cpp)
target_include_directories(vulformer_cli_adapter
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>)
target_link_libraries(vulformer_cli_adapter
    PUBLIC vulformer
    PRIVATE nlohmann_json::nlohmann_json)

add_executable(inference_cli inference_cli.cpp)
set_target_properties(inference_cli PROPERTIES
    OUTPUT_NAME "vulformer-cli"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
target_include_directories(inference_cli PRIVATE
    "${CMAKE_SOURCE_DIR}/src/libvulformer"
    "${CMAKE_SOURCE_DIR}/external/tlfloat/src/include"
    "${CMAKE_BINARY_DIR}/external/tlfloat/include")
target_link_libraries(inference_cli PRIVATE
    vulformer_cli_adapter
    m
    nlohmann_json::nlohmann_json
    tlfloat)

if(VULFORMER_DEVELOPMENT_BUILD)
    include("${CMAKE_CURRENT_SOURCE_DIR}/tester/Tests.cmake")
endif()
