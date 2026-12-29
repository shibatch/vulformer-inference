find_package(PNG 1.6 REQUIRED)
add_executable(vulformer-consistency-image consistency_image_cli.cpp)
target_link_libraries(vulformer-consistency-image PRIVATE
    vulformer_consistency_unet_objects vulformer_consistency_cpu_objects
    vulformer_consistency_generation_objects vulformer_cpu_provider
    vulformer_gemm_backend vulformer_tensor vulformer_hf_model PNG::PNG)
set_target_properties(vulformer-consistency-image PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
if(VULFORMER_ENABLE_VULKAN)
    target_compile_definitions(vulformer-consistency-image PRIVATE VULFORMER_ENABLE_VULKAN)
    target_link_libraries(vulformer-consistency-image PRIVATE
        vulformer_consistency_vulkan_objects vulformer_vulkan_provider Vulkan::Vulkan)
endif()
