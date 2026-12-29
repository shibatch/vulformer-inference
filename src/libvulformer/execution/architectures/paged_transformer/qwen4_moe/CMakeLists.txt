add_library(vulformer_qwen4_moe_package_objects OBJECT
    qwen4_moe_gguf_package.cpp
    qwen4_moe_model_package.cpp
    qwen4_ple_embedding.cpp)
vulformer_configure_architecture_target(vulformer_qwen4_moe_package_objects)
target_link_libraries(vulformer_qwen4_moe_package_objects PRIVATE
    vulformer_bytes vulformer_checked vulformer_cpu_provider vulformer_file_io
    vulformer_gguf_model vulformer_hf_model vulformer_model_instance vulformer_rotary_model
    nlohmann_json::nlohmann_json)
# Source loading binds GGUF weight views and decodes host-resident PLE rows
# through the existing CPU provider, like the other packed package adapters.
vulformer_register_architecture_role(vulformer_qwen4_moe_package_objects
    qwen4-moe package-provider-adapter)

add_library(vulformer_qwen4_moe_semantic_objects OBJECT
    qwen4_cpu_indexer.cpp
    qwen4_mtp_input.cpp
    qwen4_ple_layer.cpp
    qwen4_residual_mix.cpp
    qwen4_sparse_selection.cpp)
vulformer_configure_architecture_target(vulformer_qwen4_moe_semantic_objects)
target_link_libraries(vulformer_qwen4_moe_semantic_objects PRIVATE
    vulformer_checked vulformer_cpu_provider vulformer_model_instance)
vulformer_register_architecture_role(vulformer_qwen4_moe_semantic_objects
    qwen4-moe model-operation)

vulformer_register_architecture_family(qwen4-moe TARGETS
    vulformer_qwen4_moe_package_objects
    vulformer_qwen4_moe_semantic_objects
    vulformer_dense_transformer_semantic_objects
    vulformer_dense_transformer_physical_objects
    vulformer_paged_transformer_service_objects)
