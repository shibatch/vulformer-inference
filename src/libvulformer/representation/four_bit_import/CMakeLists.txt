add_library(vulformer_four_bit_import_objects OBJECT
    four_bit_import.cpp gguf_iq3_source.cpp gguf_iq2_source.cpp
    gguf_iq1_source.cpp gguf_q2_k_source.cpp gguf_tq_source.cpp
    gguf_extended_lowbit_source.cpp
    gguf_source_format.cpp gguf_import_plan.cpp gguf_q4_0_lossless_import.cpp)
set_target_properties(vulformer_four_bit_import_objects PROPERTIES
    POSITION_INDEPENDENT_CODE ON)
target_compile_features(vulformer_four_bit_import_objects PUBLIC cxx_std_20)
target_include_directories(vulformer_four_bit_import_objects PRIVATE
    "${CMAKE_SOURCE_DIR}/src/libvulformer")
if(VULFORMER_ENABLE_COVERAGE)
    target_compile_options(vulformer_four_bit_import_objects PRIVATE
        ${VULFORMER_COVERAGE_COMPILE_OPTIONS})
endif()

add_library(vulformer_four_bit_import STATIC
    $<TARGET_OBJECTS:vulformer_four_bit_import_objects>)
target_include_directories(vulformer_four_bit_import PUBLIC
    "${CMAKE_SOURCE_DIR}/src/libvulformer")
target_link_libraries(vulformer_four_bit_import PUBLIC
    vulformer_digest vulformer_bytes)

if(VULFORMER_DEVELOPMENT_BUILD)
    include("${CMAKE_CURRENT_SOURCE_DIR}/tester/Tests.cmake")
endif()
