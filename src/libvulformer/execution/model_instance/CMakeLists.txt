add_library(vulformer_model_instance_authority_objects OBJECT
    model_instance_authority.cpp)
add_library(vulformer_model_instance_objects OBJECT
    packed_gguf_execution_adapter.cpp)

# Retained weight representation is provider-neutral. Its direct companion
# permits pure architecture packages to consume bindings without E05/E06.
add_library(vulformer_model_weight_objects OBJECT
    packed_gguf_weight_binding.cpp
    mxfp4_weight_binding.cpp
    transformer_weight_parameter.cpp)
set_target_properties(vulformer_model_weight_objects PROPERTIES
    POSITION_INDEPENDENT_CODE ON)
target_include_directories(vulformer_model_weight_objects PRIVATE
    "${CMAKE_SOURCE_DIR}/src/libvulformer")
target_link_libraries(vulformer_model_weight_objects PRIVATE
    vulformer_checked
    vulformer_execution_protocol
    vulformer_gguf_model
    vulformer_gpt_oss_model
    vulformer_tensor)
add_library(vulformer_model_weight STATIC
    $<TARGET_OBJECTS:vulformer_model_weight_objects>)
target_include_directories(vulformer_model_weight PUBLIC
    "${CMAKE_SOURCE_DIR}/src/libvulformer")
target_link_libraries(vulformer_model_weight PRIVATE
    vulformer_checked
    vulformer_execution_protocol
    vulformer_gguf_model
    vulformer_gpt_oss_model
    vulformer_tensor)
set_target_properties(vulformer_model_instance_authority_objects PROPERTIES
    POSITION_INDEPENDENT_CODE ON)
set_target_properties(vulformer_model_instance_objects PROPERTIES
    POSITION_INDEPENDENT_CODE ON)
target_include_directories(vulformer_model_instance_authority_objects PRIVATE
    "${CMAKE_SOURCE_DIR}/src/libvulformer")
target_include_directories(vulformer_model_instance_objects PRIVATE
    "${CMAKE_SOURCE_DIR}/include"
    "${CMAKE_SOURCE_DIR}/src/libvulformer"
    "${CMAKE_SOURCE_DIR}/external/tlfloat/src/include"
    "${CMAKE_BINARY_DIR}/external/tlfloat/include"
    "${CMAKE_SOURCE_DIR}/external/nlohmann-json/include")

# Private link-closed companion for lower owners that only require issuance
# and comparison of model-instance authorities. It is not installed or
# exported; final archives aggregate the OBJECT owner directly.
add_library(vulformer_model_instance_authority STATIC
    $<TARGET_OBJECTS:vulformer_model_instance_authority_objects>)
target_include_directories(vulformer_model_instance_authority PUBLIC
    "${CMAKE_SOURCE_DIR}/src/libvulformer")

# Private link-closed companion for packed GGUF provider-selection facts.
add_library(vulformer_model_instance STATIC
    $<TARGET_OBJECTS:vulformer_model_instance_objects>)
target_include_directories(vulformer_model_instance PUBLIC
    "${CMAKE_SOURCE_DIR}/src/libvulformer")
target_link_libraries(vulformer_model_instance PRIVATE
    vulformer_gguf_model
    vulformer_identity
    vulformer_tensor)
target_link_libraries(vulformer_model_instance_objects PRIVATE
    vulformer_gguf_model
    vulformer_identity
    vulformer_tensor)
if(VULFORMER_ENABLE_VULKAN)
    target_compile_definitions(vulformer_model_instance_authority_objects PRIVATE
        VULFORMER_ENABLE_VULKAN)
    target_compile_definitions(vulformer_model_instance_objects PRIVATE
        VULFORMER_ENABLE_VULKAN)
endif()
