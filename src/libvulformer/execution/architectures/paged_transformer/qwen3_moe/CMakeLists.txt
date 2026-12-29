add_library(vulformer_qwen3_moe_package_objects OBJECT
    qwen3_moe_model_package.cpp
    qwen3_moe_production_assets.cpp)
vulformer_configure_architecture_target(
    vulformer_qwen3_moe_package_objects)
target_link_libraries(vulformer_qwen3_moe_package_objects PRIVATE
    vulformer_transformer_vulkan_model_adapter_objects
    vulformer_checked
    vulformer_execution_protocol
    vulformer_file_io
    vulformer_hf_model
    vulformer_model_instance
    nlohmann_json::nlohmann_json)

vulformer_register_architecture_role(vulformer_qwen3_moe_package_objects
    qwen3-moe package-adapter)
vulformer_register_architecture_family(qwen3-moe TARGETS
    vulformer_routed_gguf_model_objects
    vulformer_dense_transformer_semantic_objects
    vulformer_dense_transformer_physical_objects
    vulformer_paged_transformer_service_objects
    vulformer_qwen3_moe_package_objects)
