add_library(vulformer_tokenizer_common_objects OBJECT
    bpe_plan.cpp
    byte_trie.cpp
    ordered_split.cpp
    generic_tokenizer.cpp
    tokenizer_utils.cpp)
set_target_properties(vulformer_tokenizer_common_objects PROPERTIES
    POSITION_INDEPENDENT_CODE ON)
target_compile_features(vulformer_tokenizer_common_objects PUBLIC cxx_std_20)
target_include_directories(vulformer_tokenizer_common_objects PRIVATE
    "${CMAKE_SOURCE_DIR}/src/libvulformer")
target_link_libraries(vulformer_tokenizer_common_objects PRIVATE
    vulformer_utf8 vulformer_checked)
if(VULFORMER_ENABLE_COVERAGE)
    target_compile_options(vulformer_tokenizer_common_objects PRIVATE
        ${VULFORMER_COVERAGE_COMPILE_OPTIONS})
endif()

add_library(vulformer_tokenizer_common STATIC
    $<TARGET_OBJECTS:vulformer_tokenizer_common_objects>)
target_compile_features(vulformer_tokenizer_common PUBLIC cxx_std_20)
target_include_directories(vulformer_tokenizer_common PUBLIC
    "${CMAKE_SOURCE_DIR}/src/libvulformer")
target_link_libraries(vulformer_tokenizer_common PRIVATE vulformer_utf8 vulformer_checked)

if(VULFORMER_DEVELOPMENT_BUILD)
    include("${CMAKE_CURRENT_SOURCE_DIR}/tester/Tests.cmake")
endif()
