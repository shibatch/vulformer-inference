add_library(vulformer_siglip_vision_package_objects OBJECT
    siglip_vision_package.cpp)
vulformer_configure_architecture_target(vulformer_siglip_vision_package_objects)
target_link_libraries(vulformer_siglip_vision_package_objects PRIVATE
    vulformer_checked
    vulformer_execution_protocol
    vulformer_hf_model
    vulformer_safetensors
    vulformer_tensor
    nlohmann_json::nlohmann_json)

vulformer_register_architecture_role(
    vulformer_siglip_vision_package_objects siglip_vision package)

add_library(vulformer_siglip_vision_cpu_objects OBJECT siglip_vision_cpu.cpp)
vulformer_configure_architecture_target(vulformer_siglip_vision_cpu_objects)
target_link_libraries(vulformer_siglip_vision_cpu_objects PRIVATE
    vulformer_cpu_provider
    vulformer_operation_driver_contract_objects
    vulformer_request_progression)
vulformer_register_architecture_role(
    vulformer_siglip_vision_cpu_objects siglip_vision semantic-provider-preparation)

add_library(vulformer_siglip_vision_semantic_objects OBJECT siglip_vision_program.cpp)
vulformer_configure_architecture_target(vulformer_siglip_vision_semantic_objects)
target_link_libraries(vulformer_siglip_vision_semantic_objects PRIVATE
    vulformer_architecture_semantics
    vulformer_siglip_vision_cpu_objects)
vulformer_register_architecture_role(
    vulformer_siglip_vision_semantic_objects siglip_vision semantic)

set(SIGLIP_VISION_VULKAN_TARGETS)
if(VULFORMER_ENABLE_VULKAN)
    add_library(vulformer_siglip_vision_vulkan_objects OBJECT siglip_vision_vulkan.cpp)
    vulformer_configure_architecture_target(vulformer_siglip_vision_vulkan_objects)
    target_link_libraries(vulformer_siglip_vision_vulkan_objects PRIVATE
        vulformer_architecture_semantics
        vulformer_checked
        vulformer_siglip_vision_cpu_objects
        vulformer_siglip_vision_semantic_objects
        vulformer_vulkan_provider
        Vulkan::Vulkan)
    add_dependencies(vulformer_siglip_vision_vulkan_objects vulformer_vulkan_shaders)
    vulformer_register_architecture_role(
        vulformer_siglip_vision_vulkan_objects siglip_vision physical)
    list(APPEND SIGLIP_VISION_VULKAN_TARGETS vulformer_siglip_vision_vulkan_objects)
endif()

vulformer_register_architecture_family(siglip_vision STANDALONE TARGETS
    vulformer_siglip_vision_package_objects
    vulformer_siglip_vision_cpu_objects
    vulformer_siglip_vision_semantic_objects
    ${SIGLIP_VISION_VULKAN_TARGETS})

add_library(vulformer_common_vision_pixels_objects OBJECT vision_rgb_pixels.cpp)
vulformer_configure_architecture_target(vulformer_common_vision_pixels_objects)
target_link_libraries(vulformer_common_vision_pixels_objects PRIVATE
    vulformer_checked vulformer_tensor)
vulformer_register_architecture_role(
    vulformer_common_vision_pixels_objects common semantic-provider-preparation)

add_library(vulformer_gemma4_unified_vision_package_objects OBJECT
    gemma4_unified_vision_package.cpp)
vulformer_configure_architecture_target(
    vulformer_gemma4_unified_vision_package_objects)
target_link_libraries(vulformer_gemma4_unified_vision_package_objects PRIVATE
    vulformer_checked vulformer_execution_protocol
    vulformer_file_io vulformer_gguf_format vulformer_tensor)
vulformer_register_architecture_role(
    vulformer_gemma4_unified_vision_package_objects gemma4_unified_vision package)

add_library(vulformer_gemma4_unified_vision_cpu_objects OBJECT
    gemma4_unified_vision_cpu.cpp gemma4_unified_vision_pixels.cpp)
vulformer_configure_architecture_target(
    vulformer_gemma4_unified_vision_cpu_objects)
target_link_libraries(vulformer_gemma4_unified_vision_cpu_objects PRIVATE
    vulformer_cpu_provider vulformer_execution_protocol
    vulformer_common_vision_pixels_objects)
vulformer_register_architecture_role(
    vulformer_gemma4_unified_vision_cpu_objects gemma4_unified_vision semantic-provider-preparation)

set(GEMMA4_UNIFIED_VISION_VULKAN_TARGETS)
if(VULFORMER_ENABLE_VULKAN)
    add_library(vulformer_gemma4_unified_vision_vulkan_objects OBJECT
        gemma4_unified_vision_vulkan.cpp)
    vulformer_configure_architecture_target(
        vulformer_gemma4_unified_vision_vulkan_objects)
    target_link_libraries(vulformer_gemma4_unified_vision_vulkan_objects PRIVATE
        vulformer_gemma4_unified_vision_cpu_objects
        vulformer_vulkan_provider Vulkan::Vulkan)
    add_dependencies(vulformer_gemma4_unified_vision_vulkan_objects
        vulformer_vulkan_shaders)
    vulformer_register_architecture_role(
        vulformer_gemma4_unified_vision_vulkan_objects gemma4_unified_vision physical)
    list(APPEND GEMMA4_UNIFIED_VISION_VULKAN_TARGETS
        vulformer_gemma4_unified_vision_vulkan_objects)
endif()

vulformer_register_architecture_family(gemma4_unified_vision STANDALONE TARGETS
    vulformer_gemma4_unified_vision_package_objects
    vulformer_gemma4_unified_vision_cpu_objects
    ${GEMMA4_UNIFIED_VISION_VULKAN_TARGETS})

add_library(vulformer_gemma4_vision_transformer_package_objects OBJECT
    gemma4_vision_transformer_package.cpp)
vulformer_configure_architecture_target(vulformer_gemma4_vision_transformer_package_objects)
target_link_libraries(vulformer_gemma4_vision_transformer_package_objects PRIVATE
    vulformer_checked vulformer_hf_model vulformer_transformer_description)
vulformer_register_architecture_role(
    vulformer_gemma4_vision_transformer_package_objects gemma4_vision_transformer package)

add_library(vulformer_gemma4_vision_transformer_cpu_objects OBJECT
    gemma4_vision_transformer_cpu.cpp)
vulformer_configure_architecture_target(vulformer_gemma4_vision_transformer_cpu_objects)
target_link_libraries(vulformer_gemma4_vision_transformer_cpu_objects PRIVATE
    vulformer_checked vulformer_cpu_provider vulformer_execution_protocol
    vulformer_common_vision_pixels_objects)
vulformer_register_architecture_role(
    vulformer_gemma4_vision_transformer_cpu_objects gemma4_vision_transformer semantic-provider-preparation)

vulformer_register_architecture_family(gemma4_vision_transformer STANDALONE TARGETS
    vulformer_gemma4_vision_transformer_package_objects
    vulformer_gemma4_vision_transformer_cpu_objects)

if(VULFORMER_DEVELOPMENT_BUILD)
    include("${CMAKE_CURRENT_SOURCE_DIR}/tester/Tests.cmake")
endif()
