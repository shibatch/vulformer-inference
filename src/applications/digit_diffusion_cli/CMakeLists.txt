find_package(PNG 1.6 REQUIRED)
add_executable(vulformer-digit-diffusion digit_diffusion_cli.cpp)
target_link_libraries(vulformer-digit-diffusion PRIVATE
    vulformer_digit_diffusion_package_objects
    vulformer_digit_diffusion_cpu_objects vulformer_diffusion_schedule_objects
    vulformer_cpu_provider vulformer_gemm_backend vulformer_tensor
    vulformer_hf_model PNG::PNG)
set_target_properties(vulformer-digit-diffusion PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
