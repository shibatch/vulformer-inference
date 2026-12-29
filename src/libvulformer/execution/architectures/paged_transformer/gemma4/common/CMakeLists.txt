add_library(vulformer_gemma4_common_architecture_objects OBJECT
    cpu_float32_gemma4_embedding_finalization.cpp
    cpu_float32_gemma4_layer_regions.cpp
    cpu_float32_gemma4_paged_attention.cpp
    gemma4_mtp_assistant.cpp
    gemma4_mtp_cpu_draft.cpp
    gemma4_operation_executors.cpp)
if(VULFORMER_ENABLE_VULKAN)
  target_sources(vulformer_gemma4_common_architecture_objects PRIVATE
      gemma4_mtp_vulkan_reader.cpp
      gemma4_mtp_vulkan_projection.cpp)
endif()
vulformer_configure_architecture_target(
    vulformer_gemma4_common_architecture_objects)
target_link_libraries(vulformer_gemma4_common_architecture_objects PRIVATE
    vulformer_operation_driver_contract_objects
    vulformer_paged_transformer_common_objects
    vulformer_checked
    vulformer_cpu_provider
    vulformer_diagnostic_timing
    vulformer_execution_protocol
    vulformer_request_progression
    vulformer_tensor)

vulformer_register_architecture_role(vulformer_gemma4_common_architecture_objects
    common gemma4-mechanism)
