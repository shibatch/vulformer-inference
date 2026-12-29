add_library(vulformer_vulkan_provider_objects OBJECT
    single_gpu_gemm_selector.cpp
    quantized_vulkan_input_layout.cpp
    quantized_vulkan_physical_layout.cpp
    vulkan_activation_storage.cpp
    vulkan_expert_batch.cpp
    vulkan_kernel_requirements.cpp
    vulkan_kv_range_movement.cpp
    compressed_relocation.cpp
    compressed_relocation_program.cpp)
set_target_properties(vulformer_vulkan_provider_objects PROPERTIES
    POSITION_INDEPENDENT_CODE ON)
target_include_directories(vulformer_vulkan_provider_objects PRIVATE
    "${CMAKE_SOURCE_DIR}/include"
    "${CMAKE_SOURCE_DIR}/src/libvulformer"
    "${CMAKE_SOURCE_DIR}/external/tlfloat/src/include"
    "${CMAKE_BINARY_DIR}/external/tlfloat/include"
    "${CMAKE_SOURCE_DIR}/external/nlohmann-json/include"
    "${CMAKE_BINARY_DIR}/gen_include")
target_link_libraries(vulformer_vulkan_provider_objects PRIVATE
    vulformer_vulkan_runtime_companion
    vulformer_diagnostic_timing
    vulformer_checked
    vulformer_bytes
    vulformer_physical_operation
    vulformer_cpu_provider
    vulformer_service_runtime
    vulformer_execution_protocol
    Threads::Threads)
if(VULFORMER_ENABLE_VULKAN)
    target_sources(vulformer_vulkan_provider_objects PRIVATE
        physical_attention_bridge.cpp
        prepared_vulkan_transfer.cpp
        quantized_vulkan_device_representation.cpp
        quantized_vulkan_gemm.cpp
        quantized_vulkan_routed_ffn.cpp
        scheduler_visible_vulkan_transfer.cpp
        single_gpu_float32_execution.cpp
        single_gpu_paged_attention.cpp
        single_gpu_transformer_unit.cpp
        transformer_attention_provider.cpp
        vulkan_invocation_operands.cpp
        vulkan_gated_delta.cpp
        vulkan_parallel_residual.cpp
        vulkan_qwen4_indexer.cpp
        vulkan_kv_candidate_write.cpp
        vulkan_kv_compactor.cpp
        vulkan_kv_layer_movement.cpp
        vulkan_kv_page_storage.cpp
        vulkan_kv_request_reservation.cpp
        vulkan_reusable_buffer_reservation.cpp)
    set_source_files_properties(vulkan_qwen4_indexer.cpp PROPERTIES
        OBJECT_DEPENDS
        "${VULKAN_SHADER_GEN_DIR}/qwen4_sparse_indexer_0.spv.hpp;${VULKAN_SHADER_GEN_DIR}/qwen4_sparse_indexer_1.spv.hpp;${VULKAN_SHADER_GEN_DIR}/qwen4_sparse_indexer_2.spv.hpp;${VULKAN_SHADER_GEN_DIR}/qwen4_sparse_indexer_checkpoint.spv.hpp;${VULKAN_SHADER_GEN_DIR}/qwen4_sparse_attention_summary.spv.hpp;${VULKAN_SHADER_GEN_DIR}/qwen4_sparse_attention_reduce.spv.hpp;${VULKAN_SHADER_GEN_DIR}/qwen4_indexer_norm_rope.spv.hpp")
    set_source_files_properties(vulkan_parallel_residual.cpp PROPERTIES
        OBJECT_DEPENDS "${VULKAN_SHADER_GEN_DIR}/parallel_residual_fp32.spv.hpp")
    set_source_files_properties(vulkan_gated_delta.cpp PROPERTIES
        OBJECT_DEPENDS
        "${VULKAN_SHADER_GEN_DIR}/gated_delta_gates_fp32.spv.hpp;${VULKAN_SHADER_GEN_DIR}/gated_delta_conv1d_fp32.spv.hpp;${VULKAN_SHADER_GEN_DIR}/gated_delta_rule_fp32.spv.hpp;${VULKAN_SHADER_GEN_DIR}/gated_delta_conv1d_checkpoint.spv.hpp;${VULKAN_SHADER_GEN_DIR}/gated_delta_rule_checkpoint.spv.hpp")
    set_source_files_properties(single_gpu_paged_attention.cpp PROPERTIES
        OBJECT_DEPENDS
        "${VULKAN_SHADER_GEN_DIR}/m19_2_paged_attention_summary_fp32.spv.hpp;${VULKAN_SHADER_GEN_DIR}/m19_2_paged_attention_reduce_fp32.spv.hpp;${VULKAN_SHADER_GEN_DIR}/compact_mla_attention_sealed_summary_fp32.spv.hpp;${VULKAN_SHADER_GEN_DIR}/paged_attention_decode_block_fp32.spv.hpp;${VULKAN_SHADER_GEN_DIR}/paged_attention_decode_cohort_fp32.spv.hpp;${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_correctness_fp32.spv.hpp;${VULKAN_SHADER_GEN_DIR}/dtype4_activation_inventory.spv.hpp")
    set_source_files_properties(single_gpu_float32_execution.cpp PROPERTIES
        OBJECT_DEPENDS
        "${VULKAN_SHADER_GEN_DIR}/elementwise_silu_mul_fp32.spv.hpp;${VULKAN_SHADER_GEN_DIR}/elementwise_gelu_mul_fp32.spv.hpp;${VULKAN_SHADER_GEN_DIR}/elementwise_unary_fp32.spv.hpp;${VULKAN_SHADER_GEN_DIR}/argmax_fixed_direct_fp32.spv.hpp;${VULKAN_SHADER_GEN_DIR}/m19_rmsnorm_fp32.spv.hpp;${VULKAN_SHADER_GEN_DIR}/m19_residual_add_fp32.spv.hpp;${VULKAN_SHADER_GEN_DIR}/dtype4_activation_inventory.spv.hpp;${VULKAN_SHADER_GEN_DIR}/compact_mla_query_rope_fp32.spv.hpp;${VULKAN_SHADER_GEN_DIR}/m19_token_embedding_gather_fp32.spv.hpp;${VULKAN_SHADER_GEN_DIR}/m19_token_embedding_gather_bf16.spv.hpp;${VULKAN_SHADER_GEN_DIR}/f16_embedding_gather.spv.hpp;${VULKAN_SHADER_GEN_DIR}/q4_0_embedding_gather.spv.hpp;${VULKAN_SHADER_GEN_DIR}/q5_1_embedding_gather.spv.hpp;${VULKAN_SHADER_GEN_DIR}/q8_0_embedding_gather.spv.hpp;${VULKAN_SHADER_GEN_DIR}/q5_0_embedding_gather.spv.hpp;${VULKAN_SHADER_GEN_DIR}/q4_k_embedding_gather.spv.hpp;${VULKAN_SHADER_GEN_DIR}/q5_k_embedding_gather.spv.hpp;${VULKAN_SHADER_GEN_DIR}/q6_k_embedding_gather.spv.hpp")
    set_source_files_properties(quantized_vulkan_gemm.cpp PROPERTIES
        OBJECT_DEPENDS "${Q42_VULKAN_GEN_HEADERS};${VULKAN_SHADER_GEN_DIR}/silu_int16_input_convert_fixed.spv.hpp")
    target_compile_definitions(vulformer_vulkan_provider_objects PRIVATE
        VULFORMER_ENABLE_VULKAN)
    target_include_directories(vulformer_vulkan_provider_objects PRIVATE
        "${CMAKE_BINARY_DIR}/gen_include"
        ${Vulkan_INCLUDE_DIRS})
    target_link_libraries(vulformer_vulkan_provider_objects PRIVATE
        Vulkan::Vulkan)
    add_dependencies(vulformer_vulkan_provider_objects
        vulformer_vulkan_shaders
        vulformer_quantized_vulkan_shaders)
endif()

add_library(vulformer_vulkan_provider STATIC
    $<TARGET_OBJECTS:vulformer_vulkan_provider_objects>)
target_include_directories(vulformer_vulkan_provider PUBLIC
    "${CMAKE_SOURCE_DIR}/src/libvulformer")
target_link_libraries(vulformer_vulkan_provider PRIVATE
    vulformer_vulkan_runtime_companion
    vulformer_diagnostic_timing
    vulformer_checked
    vulformer_bytes
    vulformer_physical_operation
    vulformer_cpu_provider
    vulformer_service_runtime
    vulformer_execution_protocol
    Threads::Threads)
if(VULFORMER_ENABLE_VULKAN)
    target_link_libraries(vulformer_vulkan_provider PRIVATE Vulkan::Vulkan)
endif()

if(VULFORMER_DEVELOPMENT_BUILD)
    include("${CMAKE_CURRENT_SOURCE_DIR}/tester/Tests.cmake")
endif()
