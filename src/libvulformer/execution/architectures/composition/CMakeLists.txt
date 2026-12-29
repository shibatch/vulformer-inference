add_library(vulformer_architecture_composition_objects OBJECT
    default_operation_registry.cpp
    production_service_adapters.cpp)
set_target_properties(vulformer_architecture_composition_objects PROPERTIES
    POSITION_INDEPENDENT_CODE ON)
vulformer_configure_architecture_target(
    vulformer_architecture_composition_objects)
target_link_libraries(vulformer_architecture_composition_objects PRIVATE
    ${VULFORMER_LOWER_ARCHITECTURE_TARGETS}
    vulformer_checked
    vulformer_cpu_provider
    vulformer_execution_protocol
    vulformer_hf_model
    vulformer_request_progression)

vulformer_register_architecture_role(vulformer_architecture_composition_objects
    upper composition)
