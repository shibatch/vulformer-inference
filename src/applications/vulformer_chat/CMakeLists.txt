add_library(vulformer_chat_native_adapter STATIC
    web_chat_native_adapter.cpp)
target_include_directories(vulformer_chat_native_adapter PRIVATE
    "${CMAKE_SOURCE_DIR}/include"
    "${CMAKE_SOURCE_DIR}/src/libvulformer"
    "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(vulformer_chat_native_adapter PRIVATE vulformer nlohmann_json::nlohmann_json)

add_library(vulformer_application_search STATIC
    ../provider_api_keys.cpp ../web_search.cpp)
target_include_directories(vulformer_application_search PUBLIC
    "${CMAKE_SOURCE_DIR}/src/applications"
    "${CMAKE_SOURCE_DIR}/src/libvulformer")
target_link_libraries(vulformer_application_search
    PUBLIC nlohmann_json::nlohmann_json
    PRIVATE vulformer vulformer_http vulformer_reference_url Threads::Threads)

find_package(PNG REQUIRED)
find_package(JPEG REQUIRED)
find_package(OpenSSL REQUIRED COMPONENTS Crypto)
add_library(vulformer_chat_image_input STATIC chat_image_input.cpp)
target_include_directories(vulformer_chat_image_input PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_SOURCE_DIR}/src/libvulformer")
target_link_libraries(vulformer_chat_image_input PUBLIC
    nlohmann_json::nlohmann_json PRIVATE PNG::PNG JPEG::JPEG OpenSSL::Crypto)
add_library(vulformer_web_generation_modes STATIC generation_modes.cpp generation_modes_wire.cpp)
target_include_directories(vulformer_web_generation_modes PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}" PRIVATE "${CMAKE_SOURCE_DIR}/src/libvulformer")
target_link_libraries(vulformer_web_generation_modes PUBLIC nlohmann_json::nlohmann_json
    PRIVATE httplib::httplib vulformer_chat_image_input vulformer_utf8)
add_library(vulformer_agent_service STATIC agent_service.cpp)
target_include_directories(vulformer_agent_service PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_SOURCE_DIR}/include")
target_link_libraries(vulformer_agent_service PUBLIC nlohmann_json::nlohmann_json
    PRIVATE OpenSSL::Crypto Threads::Threads)

add_library(vulformer_chat_diagnostics STATIC diagnostic_log.cpp diagnostic_archive.cpp)
target_include_directories(vulformer_chat_diagnostics PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}"
    PRIVATE "${CMAKE_SOURCE_DIR}/src/libvulformer")
target_link_libraries(vulformer_chat_diagnostics PUBLIC nlohmann_json::nlohmann_json
    PRIVATE httplib::httplib ZLIB::ZLIB vulformer_bytes)

add_executable(vulformer_chat vulformer_chat.cpp web_status.cpp model_management.cpp diffusion_image_modes.cpp)
set_target_properties(vulformer_chat PROPERTIES
    OUTPUT_NAME vulformer-server
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
target_include_directories(vulformer_chat PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_SOURCE_DIR}/src/libvulformer"
    "${CMAKE_BINARY_DIR}/gen_include")
target_link_libraries(vulformer_chat PRIVATE
    vulformer_controller
    vulformer_chat_diagnostics
    vulformer_chat_native_adapter
    vulformer_agent_service
    vulformer_web_generation_modes
    vulformer_application_search
    vulformer
    httplib::httplib
    vulformer_chat_image_input
    vulformer_digit_diffusion_package_objects
    vulformer_digit_diffusion_cpu_objects
    vulformer_diffusion_schedule_objects
    vulformer_consistency_unet_objects
    vulformer_consistency_cpu_objects
    vulformer_consistency_generation_objects
    vulformer_cpu_provider vulformer_gemm_backend vulformer_tensor vulformer_hf_model
    PNG::PNG ZLIB::ZLIB
    nlohmann_json::nlohmann_json
    Threads::Threads)
if(VULFORMER_ENABLE_VULKAN)
    target_compile_definitions(vulformer_chat_diagnostics PRIVATE VULFORMER_ENABLE_VULKAN)
    target_link_libraries(vulformer_chat_diagnostics PRIVATE Vulkan::Vulkan)
    target_link_libraries(vulformer_chat PRIVATE
        vulformer_consistency_vulkan_objects vulformer_vulkan_provider Vulkan::Vulkan)
endif()

if(VULFORMER_DEVELOPMENT_BUILD)
    include("${CMAKE_CURRENT_SOURCE_DIR}/tester/Tests.cmake")
endif()
