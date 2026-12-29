add_executable(vulformer-pixart pixart_cli.cpp)
target_link_libraries(vulformer-pixart PRIVATE
    vulformer_pixart_package_objects vulformer_pixart_cpu_objects
    vulformer_diffusion_schedule_objects vulformer_file_io vulformer_hf_model
    vulformer_cpu_provider vulformer_gemm_backend vulformer_tensor)
if(VULFORMER_ENABLE_VULKAN)
    # The CLI includes the Vulkan-enabled tensor headers through pixart_cpu.hpp.
    target_link_libraries(vulformer-pixart PRIVATE Vulkan::Vulkan)
endif()
set_target_properties(vulformer-pixart PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
