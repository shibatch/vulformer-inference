add_library(vulformer_mixtral_package_objects OBJECT
    mixtral_model_package.cpp
    mixtral_production_assets.cpp)
vulformer_configure_architecture_target(vulformer_mixtral_package_objects)
target_link_libraries(vulformer_mixtral_package_objects PRIVATE
    vulformer_transformer_vulkan_model_adapter_objects
    vulformer_checked
    vulformer_execution_protocol
    vulformer_file_io
    vulformer_gguf_model
    vulformer_hf_model
    vulformer_identity
    vulformer_model_instance
    nlohmann_json::nlohmann_json)

vulformer_register_architecture_role(vulformer_mixtral_package_objects
    mixtral package-adapter)
vulformer_register_architecture_family(mixtral TARGETS
    vulformer_routed_gguf_model_objects
    vulformer_dense_transformer_semantic_objects
    vulformer_dense_transformer_physical_objects
    vulformer_paged_transformer_service_objects
    vulformer_mixtral_package_objects)
