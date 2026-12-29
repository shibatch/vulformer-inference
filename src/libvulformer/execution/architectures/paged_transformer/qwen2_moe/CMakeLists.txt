add_library(vulformer_qwen2_moe_architecture_objects OBJECT
    qwen2_moe_model_package.cpp)
vulformer_configure_architecture_target(vulformer_qwen2_moe_architecture_objects)
target_link_libraries(vulformer_qwen2_moe_architecture_objects PRIVATE
    vulformer_routed_gguf_model_objects
    vulformer_gguf_model)

# This source adapts retained GGUF parameters through common provider factories;
# the immutable DenseTransformerExecutionModel remains the lower package owner.
vulformer_register_architecture_role(vulformer_qwen2_moe_architecture_objects
    qwen2_moe package-provider-adapter)
vulformer_register_architecture_family(qwen2_moe TARGETS
    vulformer_qwen2_moe_architecture_objects
    vulformer_routed_gguf_model_objects
    vulformer_dense_transformer_semantic_objects
    vulformer_dense_transformer_physical_objects
    vulformer_paged_transformer_service_objects)
