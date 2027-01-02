cmake_minimum_required(VERSION 3.18)
if(POLICY CMP0110)
  cmake_policy(SET CMP0110 NEW)
endif()
project(vulformer LANGUAGES C CXX)
get_property(VULFORMER_MULTI_CONFIG GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if(NOT VULFORMER_MULTI_CONFIG AND "${CMAKE_BUILD_TYPE}" STREQUAL "")
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build configuration" FORCE)
endif()
include(cmake/VulformerBuildIdentity.cmake)
vulformer_add_build_identity()
find_package(Threads REQUIRED)
# Resolve GNUInstallDirs defaults before validating effective paths. Its empty
# DATADIR cache entry means "use DATAROOTDIR", including on reconfiguration.
include(GNUInstallDirs)
foreach(VULFORMER_INSTALL_DIRECTORY IN ITEMS
        CMAKE_INSTALL_BINDIR CMAKE_INSTALL_INCLUDEDIR CMAKE_INSTALL_LIBDIR
        CMAKE_INSTALL_LIBEXECDIR CMAKE_INSTALL_DATADIR)
    string(REPLACE "\\" "/" VULFORMER_INSTALL_DIRECTORY_NORMALIZED
        "${${VULFORMER_INSTALL_DIRECTORY}}")
    if("${${VULFORMER_INSTALL_DIRECTORY}}" STREQUAL "" OR
       IS_ABSOLUTE "${${VULFORMER_INSTALL_DIRECTORY}}" OR
       VULFORMER_INSTALL_DIRECTORY_NORMALIZED MATCHES "(^|/)\\.\\.(/|$)")
        message(FATAL_ERROR
            "${VULFORMER_INSTALL_DIRECTORY} must be a non-empty install-prefix-relative directory")
    endif()
endforeach()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Disable FMA for bit-perfect matching with C reference and enable the default
# compiler warning set without promoting warnings to errors.
add_compile_options(-ffp-contract=off -Wall)

# Select only the final Vulformer image; module companions and bundled
# dependencies keep their own linkage policy. All shared consumers reuse one
# image, including tests using the internal C++ surface.
option(VULFORMER_BUILD_SHARED "Build Vulformer as a shared library" ON)
option(VULFORMER_DEVELOPMENT_BUILD "Enable internal Vulformer development targets" OFF)
option(VULFORMER_BUILD_SMOKE_TESTS "Register the public installed-product smoke tests" OFF)
set(VULFORMER_EDITION "OSS" CACHE STRING "Product edition displayed at startup")
set_property(CACHE VULFORMER_EDITION PROPERTY STRINGS OSS ENTERPRISE)
if(NOT VULFORMER_EDITION STREQUAL "OSS" AND
   NOT VULFORMER_EDITION STREQUAL "ENTERPRISE")
    message(FATAL_ERROR "VULFORMER_EDITION must be OSS or ENTERPRISE")
endif()
if(VULFORMER_DEVELOPMENT_BUILD)
    if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/developer/cmake/Options.cmake")
        message(FATAL_ERROR "VULFORMER_DEVELOPMENT_BUILD requires the private developer files")
    endif()
    include(developer/cmake/Options.cmake)
else()
    set(VULFORMER_BUILD_TESTS OFF)
    set(VULFORMER_ENABLE_COVERAGE OFF)
endif()
include(cmake/VulformerPinnedSources.cmake)
vulformer_prepare_product_sources()
if(VULFORMER_BUILD_SHARED)
    set(VULFORMER_LIBRARY_TYPE SHARED)
else()
    set(VULFORMER_LIBRARY_TYPE STATIC)
endif()
set(VULFORMER_LIBRARY_FILENAME
    "${CMAKE_${VULFORMER_LIBRARY_TYPE}_LIBRARY_PREFIX}vulformer${CMAKE_${VULFORMER_LIBRARY_TYPE}_LIBRARY_SUFFIX}")
set(VULFORMER_CONTROLLER_LIBRARY_FILENAME
    "${CMAKE_${VULFORMER_LIBRARY_TYPE}_LIBRARY_PREFIX}vulformer-controller${CMAKE_${VULFORMER_LIBRARY_TYPE}_LIBRARY_SUFFIX}")

option(VULFORMER_ENABLE_DEBUG "Enable debug diagnostics" OFF)
option(VULFORMER_FULL_DEBUG_INFO
    "Use full -g in Debug builds instead of the compact -g1 default" OFF)
option(VULFORMER_ENABLE_VULKAN "Enable the Vulkan backend" ON)
option(VULFORMER_USE_LLD "Link C and C++ targets with LLVM lld" OFF)
set(VULFORMER_VULKAN_SUBMITTED_WAVE_WINDOW "4" CACHE STRING
    "Internal Vulkan submitted-WAVE window used by the backend planner")
if(NOT VULFORMER_VULKAN_SUBMITTED_WAVE_WINDOW MATCHES "^[1-9][0-9]*$")
    message(FATAL_ERROR
        "VULFORMER_VULKAN_SUBMITTED_WAVE_WINDOW must be a positive integer")
endif()
mark_as_advanced(VULFORMER_VULKAN_SUBMITTED_WAVE_WINDOW)
set(VULFORMER_RUNTIME_CONFIG_FILENAME "vulformer-runtime.json" CACHE STRING
    "Adjacent private runtime-root configuration basename")
string(LENGTH "${VULFORMER_RUNTIME_CONFIG_FILENAME}"
    VULFORMER_RUNTIME_CONFIG_FILENAME_LENGTH)
if(VULFORMER_RUNTIME_CONFIG_FILENAME STREQUAL "" OR
   VULFORMER_RUNTIME_CONFIG_FILENAME STREQUAL "." OR
   VULFORMER_RUNTIME_CONFIG_FILENAME STREQUAL ".." OR
   VULFORMER_RUNTIME_CONFIG_FILENAME STREQUAL "compile_commands.json" OR
   VULFORMER_RUNTIME_CONFIG_FILENAME_LENGTH GREATER 255 OR
   NOT VULFORMER_RUNTIME_CONFIG_FILENAME MATCHES
       "^[A-Za-z0-9][A-Za-z0-9._-]*[.]json$")
    message(FATAL_ERROR
        "VULFORMER_RUNTIME_CONFIG_FILENAME must be a non-reserved portable JSON basename of at most 255 bytes")
endif()

if(VULFORMER_USE_LLD)
    if(NOT CMAKE_C_COMPILER_ID MATCHES "Clang|GNU" OR
       NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        message(FATAL_ERROR
            "VULFORMER_USE_LLD requires Clang or GNU compiler drivers")
    endif()
    find_program(VULFORMER_LLD_EXECUTABLE NAMES ld.lld REQUIRED)
    add_link_options(-fuse-ld=lld)
    message(STATUS "Using LLVM lld: ${VULFORMER_LLD_EXECUTABLE}")
endif()

if(VULFORMER_DEVELOPMENT_BUILD)
    include(developer/cmake/Instrumentation.cmake)
endif()

install(DIRECTORY "${CMAKE_SOURCE_DIR}/include/vulformer"
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")

if(VULFORMER_ENABLE_DEBUG OR CMAKE_BUILD_TYPE STREQUAL "Debug")
    add_compile_definitions(DEBUG)
endif()

if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    message(STATUS "Configuring Robust Debug Verification Suite Mode...")
    if(VULFORMER_FULL_DEBUG_INFO)
        add_compile_options(-g)
    else()
        add_compile_options(-g1)
    endif()
    # Compress DWARF in both objects and linked binaries; installed test
    # stages copy the latter into many build-tree directories.
    add_compile_options(-gz=zstd)
    add_link_options(-gz=zstd)
    add_compile_options(
        -fsanitize=address
        -fsanitize=undefined
        -fno-omit-frame-pointer
    )
    add_link_options(
        -fsanitize=address
        -fsanitize=undefined
    )
    # Enable STL strict boundary checking
    add_definitions(-D_GLIBCXX_DEBUG)
endif()

# Options for TLFloat
set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
set(BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(TLFLOAT_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(TLFLOAT_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(TLFLOAT_ENABLE_FFTW OFF CACHE BOOL "" FORCE)
set(TLFLOAT_ENABLE_MPFR OFF CACHE BOOL "" FORCE)

# API1.5A uses one exact, static Templarity submodule and does not inherit the
# parent project's shared-library or test/package settings.
set(TEMPLARITY_BUILD_SHARED OFF CACHE BOOL "" FORCE)
set(TEMPLARITY_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(TEMPLARITY_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
set(TEMPLARITY_ENABLE_PACKAGING OFF CACHE BOOL "" FORCE)
set(TEMPLARITY_ENABLE_EMBEDDED_FALLBACK_INSTALL ON CACHE BOOL "" FORCE)
if(NOT VULFORMER_DEVELOPMENT_BUILD)
    option(TEMPLARITY_FALLBACK_ALLOW_ACQUISITION
        "Acquire Templarity's locked dependency wheels during installation" ON)
endif()
add_subdirectory(external/templarity EXCLUDE_FROM_ALL)
if(VULFORMER_BUILD_SHARED)
    # Templarity stays bundled statically, but its ABI wrapper must be PIC too.
    set_target_properties(templarity PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()
templarity_get_embedded_fallback_install_info(
    OUT_ENABLED VULFORMER_TEMPLARITY_EMBEDDED_ENABLED
    OUT_MANAGED_ROOT_RELATIVE VULFORMER_TEMPLARITY_MANAGED_ROOT_RELATIVE
    OUT_PREREQUISITE_TARGET VULFORMER_TEMPLARITY_PREREQUISITE_TARGET
    OUT_MAINTENANCE_MODULE_RELATIVE
        VULFORMER_TEMPLARITY_MAINTENANCE_MODULE_RELATIVE)
if(NOT VULFORMER_TEMPLARITY_EMBEDDED_ENABLED OR
   NOT TARGET "${VULFORMER_TEMPLARITY_PREREQUISITE_TARGET}")
    message(FATAL_ERROR
        "Templarity embedded fallback integration is unavailable")
endif()
foreach(VULFORMER_TEMPLARITY_RELATIVE_PATH IN ITEMS
        VULFORMER_TEMPLARITY_MANAGED_ROOT_RELATIVE
        VULFORMER_TEMPLARITY_MAINTENANCE_MODULE_RELATIVE)
    string(REPLACE "\\" "/" VULFORMER_TEMPLARITY_NORMALIZED_PATH
        "${${VULFORMER_TEMPLARITY_RELATIVE_PATH}}")
    if("${${VULFORMER_TEMPLARITY_RELATIVE_PATH}}" STREQUAL "" OR
       IS_ABSOLUTE "${${VULFORMER_TEMPLARITY_RELATIVE_PATH}}" OR
       VULFORMER_TEMPLARITY_NORMALIZED_PATH MATCHES "(^|/)\\.\\.(/|$)")
        message(FATAL_ERROR
            "Templarity returned an invalid prefix-relative integration path")
    endif()
endforeach()
templarity_register_embedded_fallback_install(SUPPORT_ONLY)
set(VULFORMER_TEMPLARITY_REPORT_FILENAME "fallback-provision-report.json")
set(VULFORMER_TEMPLARITY_INSTALL_SCRIPT
    "${CMAKE_CURRENT_BINARY_DIR}/InstallTemplarityFallback.cmake")
configure_file(cmake/InstallTemplarityFallback.cmake.in
    "${VULFORMER_TEMPLARITY_INSTALL_SCRIPT}" @ONLY)
install(SCRIPT "${VULFORMER_TEMPLARITY_INSTALL_SCRIPT}")
set(API1_STAGE_PREFIX "${CMAKE_CURRENT_BINARY_DIR}/api1-stage")

function(vulformer_json_string OUT VALUE)
    foreach(VULFORMER_JSON_CONTROL_CODE RANGE 1 31)
        string(ASCII ${VULFORMER_JSON_CONTROL_CODE}
            VULFORMER_JSON_CONTROL_CHARACTER)
        string(FIND "${VALUE}" "${VULFORMER_JSON_CONTROL_CHARACTER}"
            VULFORMER_JSON_CONTROL_POSITION)
        if(NOT VULFORMER_JSON_CONTROL_POSITION EQUAL -1)
            message(FATAL_ERROR
                "runtime-root JSON input contains a control character")
        endif()
    endforeach()
    string(REPLACE "\\" "\\\\" RESULT "${VALUE}")
    string(REPLACE "\"" "\\\"" RESULT "${RESULT}")
    set(${OUT} "${RESULT}" PARENT_SCOPE)
endfunction()

vulformer_json_string(VULFORMER_RUNTIME_ROOT_JSON "${API1_STAGE_PREFIX}")
configure_file(
    "${CMAKE_SOURCE_DIR}/cmake/VulformerRuntimeConfig.json.in"
    "${CMAKE_CURRENT_BINARY_DIR}/${VULFORMER_RUNTIME_CONFIG_FILENAME}"
    @ONLY)

# Derive the installed relative root entirely from GNUInstallDirs. The dummy
# layout is used only for path arithmetic and never appears in the result.
set(VULFORMER_INSTALL_LAYOUT_ROOT
    "${CMAKE_CURRENT_BINARY_DIR}/.vulformer-install-layout")
file(RELATIVE_PATH VULFORMER_INSTALLED_RUNTIME_ROOT
    "${VULFORMER_INSTALL_LAYOUT_ROOT}/${CMAKE_INSTALL_BINDIR}"
    "${VULFORMER_INSTALL_LAYOUT_ROOT}")
vulformer_json_string(VULFORMER_RUNTIME_ROOT_JSON
    "${VULFORMER_INSTALLED_RUNTIME_ROOT}")
if(VULFORMER_BUILD_SHARED)
    file(RELATIVE_PATH VULFORMER_BIN_TO_LIB
        "${VULFORMER_INSTALL_LAYOUT_ROOT}/${CMAKE_INSTALL_BINDIR}"
        "${VULFORMER_INSTALL_LAYOUT_ROOT}/${CMAKE_INSTALL_LIBDIR}")
    if(APPLE)
        set(CMAKE_INSTALL_RPATH "@loader_path/${VULFORMER_BIN_TO_LIB}")
    else()
        set(CMAKE_INSTALL_RPATH "$ORIGIN/${VULFORMER_BIN_TO_LIB}")
    endif()
endif()
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/gen_install")
configure_file(
    "${CMAKE_SOURCE_DIR}/cmake/VulformerRuntimeConfig.json.in"
    "${CMAKE_CURRENT_BINARY_DIR}/gen_install/${VULFORMER_RUNTIME_CONFIG_FILENAME}"
    @ONLY)
install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/gen_install/${VULFORMER_RUNTIME_CONFIG_FILENAME}"
    DESTINATION "${CMAKE_INSTALL_BINDIR}")

file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/gen_include")
configure_file(
    "${CMAKE_SOURCE_DIR}/cmake/TemplarityIntegrationConfig.hpp.in"
    "${CMAKE_CURRENT_BINARY_DIR}/gen_include/templarity_integration_config.hpp"
    @ONLY)
set_target_properties(templarity_core_objects templarity PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED YES)
if(CMAKE_BUILD_TYPE STREQUAL "Debug" AND
   CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    # Templarity exposes only a C ABI to Vulformer.  Its recursive JSON value
    # representation is not compatible with libstdc++ debug-container mode,
    # so keep that parent-only ABI instrumentation out of the private static
    # dependency while retaining ASan/UBSan and assertions.
    target_compile_options(templarity_core_objects PRIVATE -U_GLIBCXX_DEBUG)
    target_compile_options(templarity PRIVATE -U_GLIBCXX_DEBUG)
endif()

# Add tlfloat subdirectory
add_subdirectory(external/tlfloat)
if(VULFORMER_BUILD_SHARED AND TARGET tlfloat)
    set_target_properties(tlfloat PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()

# Options for cpp-httplib
set(HTTPLIB_REQUIRE_OPENSSL OFF CACHE BOOL "" FORCE)
set(HTTPLIB_REQUIRE_ZLIB OFF CACHE BOOL "" FORCE)

# Add cpp-httplib subdirectory
add_subdirectory(external/cpp-httplib)

# Options for nlohmann-json
set(JSON_BuildTests OFF CACHE BOOL "" FORCE)
set(JSON_Install OFF CACHE BOOL "" FORCE)

# Add nlohmann-json subdirectory
add_subdirectory(external/nlohmann-json)

# Native output languages share one pinned, private PCRE2 byte matcher. Keep
# third-party options local: no shared-library policy or test option leaks into
# other dependencies, and no Python/runtime package is needed.
function(vulformer_configure_output_language_engine)
    if(NOT EXISTS "${CMAKE_SOURCE_DIR}/external/pcre2/deps/sljit/sljit_src/sljitLir.c")
        message(FATAL_ERROR
            "PCRE2/SLJIT submodules are missing; run git submodule update --init --recursive")
    endif()
    set(BUILD_SHARED_LIBS OFF)
    set(PCRE2_BUILD_PCRE2_8 ON)
    set(PCRE2_BUILD_PCRE2_16 OFF)
    set(PCRE2_BUILD_PCRE2_32 OFF)
    set(PCRE2_BUILD_PCRE2GREP OFF)
    set(PCRE2_BUILD_TESTS OFF)
    # PCRE2 uses set(CACHE) under pre-CMP0126 policies. A normal variable
    # alone is lost on first configure; JIT is required, including CMake 3.18.
    set(PCRE2_SUPPORT_JIT ON CACHE BOOL "Required native output language JIT" FORCE)
    # Joint tool catalogs exceed the default 16-bit compiled-pattern offsets.
    # Keep the matcher's existing construction/source budgets authoritative.
    set(PCRE2_LINK_SIZE 4 CACHE STRING "Native output language pattern offsets" FORCE)
    add_subdirectory(external/pcre2 EXCLUDE_FROM_ALL)
    set_target_properties(pcre2-8-static PROPERTIES POSITION_INDEPENDENT_CODE ON)
endfunction()
vulformer_configure_output_language_engine()

file(RELATIVE_PATH VULFORMER_CONFIG_TO_PREFIX
    "/${CMAKE_INSTALL_LIBDIR}/cmake/Vulformer/" "/")

if(VULFORMER_DEVELOPMENT_BUILD)
    include(developer/cmake/BrowserTests.cmake)
    include(developer/cmake/ModelFixtures.cmake)
    enable_testing()
    file(WRITE "${CMAKE_BINARY_DIR}/CTestCustom.cmake"
        "set(CTEST_CUSTOM_TEST_OUTPUT_TRUNCATION middle)\n")
endif()

if(VULFORMER_ENABLE_VULKAN)
    include("${CMAKE_SOURCE_DIR}/cmake/VulformerVulkanHeaders.cmake")

    include("${CMAKE_SOURCE_DIR}/cmake/VulformerGlslang.cmake")

    add_executable(bin2c src/tools/bin2c.cpp)
    add_executable(vulformer_spirv_numeric_contract
        src/tools/spirv_numeric_contract.cpp)

    function(embed_shader SOURCE_FILE VAR_NAME HEADER_FILE)
        get_filename_component(SOURCE_ABS ${SOURCE_FILE} ABSOLUTE)
        get_filename_component(SOURCE_NAME ${SOURCE_FILE} NAME)
        set(SPV_FILE "${CMAKE_CURRENT_BINARY_DIR}/${SOURCE_NAME}.spv")
        set(SCALAR_EMBEDDING_INCLUDES)
        if(SOURCE_FILE MATCHES "iq4_(nl|xs)_embedding_gather\\.comp$")
            list(APPEND SCALAR_EMBEDDING_INCLUDES
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/iq4_embedding_gather.glsl"
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/iq4_codebook.glsl")
        endif()
        if(SOURCE_FILE MATCHES "/gemm_(fp32|bf16_weight)_(no_bias|bias)\\.comp$")
            list(APPEND SCALAR_EMBEDDING_INCLUDES
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/gemm_fixed_operands.glsl"
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/fixed_storage_activation.glsl"
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/fixed_storage_fp32.glsl"
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/invocation_operand_arguments.glsl")
        endif()
        if(SOURCE_FILE MATCHES "packed_int16_input_convert")
            list(APPEND SCALAR_EMBEDDING_INCLUDES
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/fixed_storage_activation.glsl"
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/fixed_storage_fp32.glsl"
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/converted_input_operand_addresses.glsl")
        endif()
        if(SOURCE_FILE MATCHES "compact_mla_query_rope_fp32")
            list(APPEND SCALAR_EMBEDDING_INCLUDES
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/fixed_storage_fp32.glsl")
        endif()
        if(SOURCE_FILE MATCHES "(expert_row_map|packed_int16_input_convert)\\.comp$")
            list(APPEND SCALAR_EMBEDDING_INCLUDES
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/invocation_operand_arguments.glsl")
        endif()
        if(SOURCE_FILE MATCHES "token_embedding_gather_(fp32|bf16)\\.comp$")
            list(APPEND SCALAR_EMBEDDING_INCLUDES
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/scalar_embedding_gather.glsl")
        endif()
        if(SOURCE_FILE MATCHES "iq4_(nl|xs)_embedding_gather\\.comp$")
            list(APPEND SCALAR_EMBEDDING_INCLUDES
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/iq4_embedding_gather.glsl")
        endif()
        if(SOURCE_FILE MATCHES "(paged_kv_encode_block|compact_mla_attention_summary_fp32)\\.comp$")
            list(APPEND SCALAR_EMBEDDING_INCLUDES
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/paged_kv_block_codec.glsl")
        endif()

        if(SOURCE_FILE MATCHES "((elementwise_(unary|silu_mul|gelu_mul)|residual_add|rmsnorm|row_sigmoid_multiply|grouped_gate_activation|a4_2_gpt_oss_swiglu)_fp32|gemm_(fp32|bf16_weight)_(no_bias|bias))\\.comp$")
            list(APPEND SCALAR_EMBEDDING_INCLUDES
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/invocation_activation_operands.glsl"
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/invocation_operand_arguments.glsl")
        endif()

        if(SOURCE_FILE MATCHES "/(gated_delta_.*|float32_affine_normalization|float32_image_layout|float32_bidirectional_attention|float32_weighted_embedding|vision_unpack_patches|gemma4_unified_vision_positions)\\.comp$")
            list(APPEND SCALAR_EMBEDDING_INCLUDES
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/fixed_storage_fp32.glsl"
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/invocation_operand_arguments.glsl")
        endif()
        if(SOURCE_FILE MATCHES "/(gated_delta_gates|row_sigmoid_multiply|elementwise_unary|elementwise_gelu_mul)_fp32\\.comp$")
            list(APPEND SCALAR_EMBEDDING_INCLUDES
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/float32_activation_math.glsl")
        endif()
        add_custom_command(
            OUTPUT ${SPV_FILE}
            COMMAND "${GLSLANG_VALIDATOR}" -V
                "-I${CMAKE_SOURCE_DIR}/src/libvulformer/shaders"
                "${SOURCE_ABS}" -o "${SPV_FILE}"
            DEPENDS ${SOURCE_ABS} ${GLSLANG_VALIDATOR} ${VULFORMER_GLSLANG_DEPENDENCY}
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/int16_input_quantization.glsl"
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/activation_storage.glsl"
                ${SCALAR_EMBEDDING_INCLUDES}
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/q3_k_decode.glsl"
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/signed_scale_k_embedding_gather.glsl"
            COMMENT "Compiling shader ${SOURCE_NAME}"
            VERBATIM
        )

        add_custom_command(
            OUTPUT ${HEADER_FILE}
            COMMAND $<TARGET_FILE:bin2c> "${SPV_FILE}" "${HEADER_FILE}" "${VAR_NAME}"
            DEPENDS ${SPV_FILE} bin2c
            COMMENT "Embedding SPIR-V ${SPV_FILE} into ${HEADER_FILE}"
            VERBATIM
        )
    endfunction()

    # Preserve a numerical selector symbol without compiling another module.
    # Canonical shader output remains owned by embed_shader_variant.
    function(alias_shader_variant VAR_NAME HEADER_FILE TARGET_VAR TARGET_HEADER)
        get_filename_component(TARGET_HEADER_NAME "${TARGET_HEADER}" NAME)
        file(GENERATE OUTPUT "${HEADER_FILE}" CONTENT
            "#pragma once\n#include \"${TARGET_HEADER_NAME}\"\ninline constexpr auto &${VAR_NAME} = ${TARGET_VAR};\n")
    endfunction()

    # ACTIVE_M is allocation capacity; the shader's dynamic M is the exact
    # request row count. Share compilation for 3/4, 5..8, 9..16 and 17..32.
    function(gemm_compiled_row_capacity ROWS RESULT)
        set(CAPACITY 1)
        while(CAPACITY LESS ROWS)
            math(EXPR CAPACITY "${CAPACITY} * 2")
        endwhile()
        set(${RESULT} ${CAPACITY} PARENT_SCOPE)
    endfunction()

    function(embed_shader_variant SOURCE_FILE VAR_NAME HEADER_FILE)
        get_filename_component(SOURCE_ABS ${SOURCE_FILE} ABSOLUTE)
        set(SPV_FILE "${CMAKE_CURRENT_BINARY_DIR}/${VAR_NAME}.spv")
        # Native spans identify numerical recipes; execution uses only BDA.
        # Compile that canonical body once and retain the old selector symbol
        # as a reference. Layout4/5 associations have identical BDA words.
        if(SOURCE_FILE MATCHES "/((f16|q4_0|q5_0|q5_1|q8_0|q3_k|q4_k|q5_k|q6_k|mxfp4|iq4_nl|iq4_xs|four_bit_palette|packed_int8_input)_gemm|q5_0_(output_(parallel_m1|row_tiled)|scalar_row_tiled))\\.comp$"
           AND NOT "-DVULFORMER_GROUPED_EXPERT_ROWS=1" IN_LIST ARGN
           AND NOT "-DVULFORMER_INVOCATION_OPERANDS=1" IN_LIST ARGN
           AND NOT "-DVULFORMER_FIXED_STORAGE_PRIMARY=1" IN_LIST ARGN
           AND NOT DEFINED PROJECTION_ARGUMENT_INVENTORY_HEADER)
            # Only recipes preceding the inventory freeze are production
            # selectors. Later standalone modules retain their direct test ABI.
            set(PROJECTION_ARGUMENT_BINDING 4)
            if(SOURCE_FILE MATCHES "/(mxfp4_gemm|q5_0_output_(parallel_m1|row_tiled))\\.comp$"
               OR "-DQ8ACT_WEIGHT_FORMAT=39" IN_LIST ARGN)
                set(PROJECTION_ARGUMENT_BINDING 5)
            endif()
            foreach(PROJECTION_NATIVE_OPTION IN LISTS ARGN)
                if(PROJECTION_NATIVE_OPTION MATCHES "^-DVULFORMER_DEVICE_ACTIVE_ROW_BINDING=([0-9]+)$")
                    math(EXPR PROJECTION_ARGUMENT_BINDING "${CMAKE_MATCH_1} + 1")
                endif()
            endforeach()
            set(PROJECTION_ARGUMENT_BINDINGS ${PROJECTION_ARGUMENT_BINDING})
            if(PROJECTION_ARGUMENT_BINDING EQUAL 4 AND
               (SOURCE_FILE MATCHES "/q5_0_.*\\.comp$" OR
                (SOURCE_FILE MATCHES "/packed_int8_input_gemm\\.comp$" AND
                 "-DQ8ACT_WEIGHT_FORMAT=6" IN_LIST ARGN)))
                list(APPEND PROJECTION_ARGUMENT_BINDINGS 5)
            endif()
            string(REPLACE ".spv.hpp" "_fixed.spv.hpp"
                PROJECTION_FIXED_HEADER "${HEADER_FILE}")
            set(PROJECTION_FIXED_SYMBOL "${VAR_NAME}Fixed")
            embed_shader_variant("${SOURCE_FILE}" "${PROJECTION_FIXED_SYMBOL}"
                "${PROJECTION_FIXED_HEADER}" ${ARGN}
                "-DVULFORMER_INVOCATION_OPERANDS=1"
                "-DVULFORMER_FIXED_STORAGE_PRIMARY=1")
            alias_shader_variant("${VAR_NAME}" "${HEADER_FILE}"
                "${PROJECTION_FIXED_SYMBOL}" "${PROJECTION_FIXED_HEADER}")
            set_property(GLOBAL APPEND PROPERTY VULFORMER_PROJECTION_ARGUMENT_HEADERS
                "${PROJECTION_FIXED_HEADER}")
            foreach(PROJECTION_SELECTED_BINDING IN LISTS PROJECTION_ARGUMENT_BINDINGS)
                set_property(GLOBAL APPEND PROPERTY VULFORMER_PROJECTION_ARGUMENT_RECIPES
                    "${VAR_NAME}|${PROJECTION_FIXED_SYMBOL}|${HEADER_FILE}|${PROJECTION_FIXED_HEADER}|${PROJECTION_SELECTED_BINDING}")
            endforeach()
            return()
        endif()
        set(SHADER_INCLUDES
            "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/activation_storage.glsl")
        if(SOURCE_FILE MATCHES "/(row_sigmoid_multiply|elementwise_unary|elementwise_gelu_mul)_fp32\\.comp$")
            list(APPEND SHADER_INCLUDES
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/float32_activation_math.glsl")
        endif()
        if(SOURCE_FILE MATCHES "packed_int16_input_convert")
            list(APPEND SHADER_INCLUDES
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/fixed_storage_activation.glsl"
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/fixed_storage_fp32.glsl")
        endif()
        if(SOURCE_FILE MATCHES "/gemm_(fp32|bf16_weight)_(no_bias|bias)\\.comp$")
            list(APPEND SHADER_INCLUDES
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/gemm_fixed_operands.glsl"
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/fixed_storage_activation.glsl"
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/fixed_storage_fp32.glsl"
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/invocation_operand_arguments.glsl")
        endif()
        if(SOURCE_FILE MATCHES "/(compiled_)?split_half_rope_fp32\\.comp$")
            list(APPEND SHADER_INCLUDES
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/split_half_rope_pair.glsl")
        endif()
        if(SOURCE_FILE MATCHES "/compiled_(split_half|interleaved)_rope_fp32\\.comp$")
            list(APPEND SHADER_INCLUDES
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/compiled_rope_argument_roots.glsl"
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/fixed_storage_activation.glsl"
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/fixed_storage_fp32.glsl"
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/invocation_operand_arguments.glsl")
        endif()
        if(SOURCE_FILE MATCHES "/(split_half|interleaved)_rope_fp32\\.comp$")
            list(APPEND SHADER_INCLUDES
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/rope_storage_operands.glsl"
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/fixed_storage_activation.glsl"
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/fixed_storage_fp32.glsl"
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/invocation_operand_arguments.glsl")
        endif()
        if(SOURCE_FILE MATCHES "(argmax_fp32|integer_sampling_(cdf|mass|radix|nucleus)|paged_kv_encode_block|elementwise_(unary|silu_mul|gelu_mul)_fp32|a4_2_gpt_oss_swiglu_fp32|row_sigmoid_multiply_fp32|grouped_gate_activation_fp32|rmsnorm_fp32|residual_add_fp32)\\.comp$")
            list(APPEND SHADER_INCLUDES
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/fixed_storage_fp32.glsl")
        endif()
        if(SOURCE_FILE MATCHES "(expert_row_map|integer_sampling_(cdf|mass|radix|nucleus)|paged_kv_encode_block|packed_int(8|16)_input_convert|silu_int16_input_convert)\\.comp$")
            list(APPEND SHADER_INCLUDES
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/invocation_operand_arguments.glsl")
        endif()
        if(SOURCE_FILE MATCHES "(argmax_fp32|integer_sampling_radix)\\.comp$")
            list(APPEND SHADER_INCLUDES
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/float32_rank_order.glsl")
        endif()
        if(SOURCE_FILE MATCHES "integer_sampling_(cdf|mass|nucleus)\\.comp$")
            list(APPEND SHADER_INCLUDES
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/sampling_integer.glsl")
        endif()
        if(SOURCE_FILE MATCHES "integer_sampling_(cdf|nucleus)\\.comp$")
            list(APPEND SHADER_INCLUDES
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/sampling_cdf_prefix.glsl")
        endif()
        if(SOURCE_FILE MATCHES "silu_int16_input_convert\\.comp$")
            list(APPEND SHADER_INCLUDES
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/fixed_storage_fp32.glsl")
        endif()
        if(SOURCE_FILE MATCHES "packed_int(8|16)_input_convert\\.comp$")
            list(APPEND SHADER_INCLUDES
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/converted_input_operand_addresses.glsl")
        endif()
        if(SOURCE_FILE MATCHES "((elementwise_(unary|silu_mul|gelu_mul)|residual_add|rmsnorm|row_sigmoid_multiply|grouped_gate_activation|a4_2_gpt_oss_swiglu)_fp32|gemm_(fp32|bf16_weight)_(no_bias|bias))\\.comp$")
            list(APPEND SHADER_INCLUDES
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/invocation_activation_operands.glsl"
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/invocation_operand_arguments.glsl")
        endif()
        if(SOURCE_FILE MATCHES "q5_0_(output_(parallel_m1|row_tiled)|scalar_row_tiled)\\.comp$")
            list(APPEND SHADER_INCLUDES
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/q5_0_activation_arithmetic.glsl")
        endif()
        if(SOURCE_FILE MATCHES "(q[36]_k_(gemm|embedding_gather)|packed_int8_input_gemm)\\.comp$")
            list(APPEND SHADER_INCLUDES
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/q3_k_decode.glsl")
        endif()
        if(SOURCE_FILE MATCHES "(iq4_(nl|xs)_(gemm|embedding_gather)|packed_int8_input_gemm)\\.comp$")
            list(APPEND SHADER_INCLUDES
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/iq4_codebook.glsl")
        endif()
        if(SOURCE_FILE MATCHES "token_embedding_gather_(fp32|bf16)\\.comp$")
            list(APPEND SHADER_INCLUDES
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/scalar_embedding_gather.glsl")
        endif()
        if(SOURCE_FILE MATCHES "(embedding_gather|signed_scale_k_embedding_gather|iq4_embedding_gather)\\.(comp|glsl)$")
            list(APPEND SHADER_INCLUDES
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/packed_embedding_storage.glsl")
        endif()
        if(SOURCE_FILE MATCHES "q[36]_k_gemm\\.comp$")
            list(APPEND SHADER_INCLUDES
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/signed_scale_k_gemm.glsl")
        elseif(SOURCE_FILE MATCHES "q[36]_k_embedding_gather\\.comp$")
            list(APPEND SHADER_INCLUDES
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/signed_scale_k_embedding_gather.glsl")
        endif()
        if(SOURCE_FILE MATCHES "iq4_(nl|xs)_gemm\\.comp$")
            list(APPEND SHADER_INCLUDES
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/iq4_gemm.glsl")
        elseif(SOURCE_FILE MATCHES "iq4_(nl|xs)_embedding_gather\\.comp$")
            list(APPEND SHADER_INCLUDES
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/iq4_embedding_gather.glsl")
        endif()
        if(SOURCE_FILE MATCHES "(packed_int16_input_convert|silu_int16_input_convert|packed_int8_input_gemm|paged_attention_compiled_decode_cohort_fp32)\\.comp$")
            list(APPEND SHADER_INCLUDES
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/int16_input_quantization.glsl")
        endif()
        if(SOURCE_FILE MATCHES "(_gemm|q5_0_(output_(parallel_m1|row_tiled)|scalar_row_tiled))\\.comp$")
            list(APPEND SHADER_INCLUDES
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/projection_activation_buffers.glsl"
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/projection_operand_addresses.glsl"
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/projection_weight_pointers.glsl"
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/grouped_expert_rows.glsl"
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/grouped_expert_parameters.glsl"
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/invocation_operand_arguments.glsl"
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/device_active_rows.glsl")
        endif()
        if(SOURCE_FILE MATCHES "(f16|q4_0|q5_0|q5_1|q8_0|q3_k|q4_k|q5_k|q6_k|iq4_nl|iq4_xs|four_bit_palette)_gemm\\.comp$" OR
           SOURCE_FILE MATCHES "q5_0_(output_(parallel_m1|row_tiled)|scalar_row_tiled)\\.comp$")
            list(APPEND SHADER_INCLUDES
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/projection_weight_bias_buffers.glsl"
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/projection_weight_bias_access.glsl")
        endif()
        if(SOURCE_FILE MATCHES "q5_0_(gemm|output_(parallel_m1|row_tiled)|scalar_row_tiled)\\.comp$")
            list(APPEND SHADER_INCLUDES
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/q5_0_projection_access.glsl")
        endif()
        if(SOURCE_FILE MATCHES "(f16_gemm|packed_int8_input_gemm)\\.comp$")
            list(APPEND SHADER_INCLUDES
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/workgroup_dot_reduction.glsl")
        endif()
        if("-DQ8ACT_WIDE_REGISTER_TILE=1" IN_LIST ARGN)
            list(APPEND SHADER_INCLUDES
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/packed_k_int16_register_tile.glsl")
        endif()
        if("-DQ8ACT_COOPERATIVE_MATRIX=1" IN_LIST ARGN)
            list(APPEND SHADER_INCLUDES
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/packed_k_block_cooperative_matrix.glsl")
        endif()
        if(SOURCE_FILE MATCHES "packed_k_prefill_matrix_fp32\\.comp$")
            foreach(PROJECTION_INCLUDE IN ITEMS fixed_storage_fp32
                    projection_operand_addresses projection_weight_pointers
                    invocation_operand_arguments)
                list(APPEND SHADER_INCLUDES
                    "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/${PROJECTION_INCLUDE}.glsl")
            endforeach()
        endif()
        if(SOURCE_FILE MATCHES "paged_attention_compiled_(decode_.*|prefill_(tiled|matrix)_fp32)\\.comp$")
            list(APPEND SHADER_INCLUDES
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/paged_attention_compiled_decode_push.glsl"
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/paged_attention_compiled_decode_operands.glsl"
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/paged_attention_compiled_current_roots.glsl"
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/fixed_storage_activation.glsl"
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/fixed_storage_fp32.glsl"
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/paged_kv_block_codec.glsl")
        endif()
        if(SOURCE_FILE MATCHES "paged_attention_nv2_q8_split_reduce\\.comp$")
            list(APPEND SHADER_INCLUDES
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/paged_attention_compiled_decode_push.glsl"
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/paged_attention_compiled_current_roots.glsl"
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/fixed_storage_fp32.glsl")
        endif()
        if(SOURCE_FILE MATCHES "compact_mla_attention_summary_fp32\\.comp$")
            list(APPEND SHADER_INCLUDES
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/paged_attention_summary_visibility.glsl"
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/invocation_operand_arguments.glsl"
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/paged_kv_block_codec.glsl"
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/fixed_storage_fp32.glsl")
        endif()
        if(SOURCE_FILE MATCHES "paged_attention_(summary|fused|reduce|decode_block)_fp32")
            list(APPEND SHADER_INCLUDES
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/invocation_operand_arguments.glsl")
        endif()
        if(SOURCE_FILE MATCHES "paged_attention_(summary|fused)_fp32")
            list(APPEND SHADER_INCLUDES
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/paged_attention_summary_visibility.glsl"
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/paged_attention_summary_operands.glsl"
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/paged_kv_block_read.glsl"
                "${CMAKE_SOURCE_DIR}/src/libvulformer/shaders/paged_kv_block_codec.glsl")
        endif()
        set(DTYPE4_CORRECTNESS_VARIANT OFF)
        foreach(SHADER_ARGUMENT IN LISTS ARGN)
            if(SHADER_ARGUMENT STREQUAL "-DVULFORMER_COMPUTATION_MODE=1")
                set(DTYPE4_CORRECTNESS_VARIANT ON)
            endif()
        endforeach()
        if(DTYPE4_CORRECTNESS_VARIANT)
            set(RAW_SPV_FILE "${CMAKE_CURRENT_BINARY_DIR}/${VAR_NAME}.raw.spv")
            add_custom_command(
                OUTPUT ${RAW_SPV_FILE}
                COMMAND "${GLSLANG_VALIDATOR}" -V
                    "-I${CMAKE_SOURCE_DIR}/src/libvulformer/shaders" ${ARGN}
                    "${SOURCE_ABS}" -o "${RAW_SPV_FILE}"
                DEPENDS ${SOURCE_ABS} ${SHADER_INCLUDES} ${GLSLANG_VALIDATOR} ${VULFORMER_GLSLANG_DEPENDENCY}
                COMMENT "Compiling correctness shader variant ${VAR_NAME}"
                VERBATIM
            )
            add_custom_command(
                OUTPUT ${SPV_FILE}
                COMMAND $<TARGET_FILE:vulformer_spirv_numeric_contract>
                    "${RAW_SPV_FILE}" "${SPV_FILE}"
                DEPENDS ${RAW_SPV_FILE} vulformer_spirv_numeric_contract
                COMMENT "Applying correctness contract to ${VAR_NAME}"
                VERBATIM
            )
        else()
            add_custom_command(
                OUTPUT ${SPV_FILE}
                COMMAND "${GLSLANG_VALIDATOR}" -V
                    "-I${CMAKE_SOURCE_DIR}/src/libvulformer/shaders" ${ARGN}
                    "${SOURCE_ABS}" -o "${SPV_FILE}"
                DEPENDS ${SOURCE_ABS} ${SHADER_INCLUDES} ${GLSLANG_VALIDATOR} ${VULFORMER_GLSLANG_DEPENDENCY}
                COMMENT "Compiling shader variant ${VAR_NAME}"
                VERBATIM
            )
        endif()
        add_custom_command(
            OUTPUT ${HEADER_FILE}
            COMMAND $<TARGET_FILE:bin2c> "${SPV_FILE}" "${HEADER_FILE}" "${VAR_NAME}"
            DEPENDS ${SPV_FILE} bin2c
            COMMENT "Embedding SPIR-V ${SPV_FILE} into ${HEADER_FILE}"
            VERBATIM
        )

    endfunction()

    set(VULKAN_SHADER_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/gen_include/shaders")
    # Generated outputs belong to this configuration. An older cached list can
    # retain retired shader filenames even after all current rules are correct.
    unset(VULKAN_GEN_HEADERS CACHE)
    set(VULKAN_GEN_HEADERS "")
    file(MAKE_DIRECTORY ${VULKAN_SHADER_GEN_DIR})

    embed_shader("src/libvulformer/shaders/reverse_exchange.comp" kReverseExchangeSpv
        "${VULKAN_SHADER_GEN_DIR}/reverse_exchange.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/reverse_exchange.spv.hpp")
    embed_shader("src/libvulformer/shaders/relocation_compressed.comp" kRelocationCompressedSpv
        "${VULKAN_SHADER_GEN_DIR}/relocation_compressed.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/relocation_compressed.spv.hpp")
    embed_shader("src/libvulformer/shaders/relocation_memmove.comp" kRelocationMemmoveSpv
        "${VULKAN_SHADER_GEN_DIR}/relocation_memmove.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/relocation_memmove.spv.hpp")
    embed_shader("src/libvulformer/shaders/relocation_chain.comp" kRelocationChainSpv
        "${VULKAN_SHADER_GEN_DIR}/relocation_chain.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/relocation_chain.spv.hpp")
    foreach(RELOCATION_QUAD IN ITEMS relocation_memmove relocation_chain)
        embed_shader_variant("src/libvulformer/shaders/${RELOCATION_QUAD}.comp"
            "k_${RELOCATION_QUAD}_quad_spv"
            "${VULKAN_SHADER_GEN_DIR}/${RELOCATION_QUAD}_quad.spv.hpp" "-DQUAD=1")
        list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/${RELOCATION_QUAD}_quad.spv.hpp")
    endforeach()
    foreach(RELOCATION_SHADER IN ITEMS relocation_bands relocation_wave)
        embed_shader("src/libvulformer/shaders/${RELOCATION_SHADER}.comp"
            "k_${RELOCATION_SHADER}_spv"
            "${VULKAN_SHADER_GEN_DIR}/${RELOCATION_SHADER}.spv.hpp")
        list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/${RELOCATION_SHADER}.spv.hpp")
    endforeach()
    embed_shader("src/libvulformer/shaders/rotation_tiled.comp" kRotationTiledSpv
        "${VULKAN_SHADER_GEN_DIR}/rotation_tiled.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/rotation_tiled.spv.hpp")

    embed_shader("src/libvulformer/shaders/float32_weighted_embedding.comp"
        k_float32_weighted_embedding_spv
        "${VULKAN_SHADER_GEN_DIR}/float32_weighted_embedding.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS
        "${VULKAN_SHADER_GEN_DIR}/float32_weighted_embedding.spv.hpp")

    foreach(IMAGE_SHADER IN ITEMS float32_affine_normalization
            float32_bidirectional_attention float32_image_layout
            vision_unpack_patches gemma4_unified_vision_positions)
        embed_shader(
            "src/libvulformer/shaders/${IMAGE_SHADER}.comp"
            "k_${IMAGE_SHADER}_spv"
            "${VULKAN_SHADER_GEN_DIR}/${IMAGE_SHADER}.spv.hpp")
        list(APPEND VULKAN_GEN_HEADERS
            "${VULKAN_SHADER_GEN_DIR}/${IMAGE_SHADER}.spv.hpp")
    endforeach()

    embed_shader(
        "src/libvulformer/shaders/prepared_gemm_fp32.comp"
        "kPreparedGemmFp32Spv"
        "${VULKAN_SHADER_GEN_DIR}/prepared_gemm_fp32.spv.hpp"
    )
    embed_shader(
        "src/libvulformer/shaders/elementwise_mul_fp32.comp"
        "kElementwiseMulFp32Spv"
        "${VULKAN_SHADER_GEN_DIR}/elementwise_mul_fp32.spv.hpp"
    )
    embed_shader_variant(
        "src/libvulformer/shaders/elementwise_silu_mul_fp32.comp"
        "kElementwiseSiluMulFp32Spv"
        "${VULKAN_SHADER_GEN_DIR}/elementwise_silu_mul_fp32.spv.hpp"
        "-DVULFORMER_FIXED_STORAGE_DIRECT=1"
        "-DVULFORMER_FIXED_STORAGE_PRIMARY=1"
    )
    embed_shader(
        "src/libvulformer/shaders/elementwise_gelu_mul_fp32.comp"
        "kElementwiseGeluMulFp32Spv"
        "${VULKAN_SHADER_GEN_DIR}/elementwise_gelu_mul_fp32.spv.hpp"
    )
    embed_shader(
        "src/libvulformer/shaders/elementwise_unary_fp32.comp"
        "kElementwiseUnaryFp32Spv"
        "${VULKAN_SHADER_GEN_DIR}/elementwise_unary_fp32.spv.hpp"
    )
    embed_shader_variant(
        "src/libvulformer/shaders/integer_sampling_nucleus.comp"
        "kIntegerSamplingNucleusDirectSpv"
        "${VULKAN_SHADER_GEN_DIR}/integer_sampling_nucleus_direct.spv.hpp"
        "-DVULFORMER_FIXED_STORAGE_DIRECT=1"
        "-DVULFORMER_FIXED_STORAGE_PRIMARY=1")
    embed_shader_variant(
        "src/libvulformer/shaders/integer_sampling_nucleus.comp"
        "kIntegerSamplingNucleusSpv"
        "${VULKAN_SHADER_GEN_DIR}/integer_sampling_nucleus.spv.hpp"
        "-DVULFORMER_INVOCATION_OPERANDS=1"
        "-DVULFORMER_FIXED_STORAGE_TABLE=1"
        "-DVULFORMER_FIXED_STORAGE_PRIMARY=1")
    foreach(SAMPLING_RADIX_PHASE RANGE 0 2)
        embed_shader_variant(
            "src/libvulformer/shaders/integer_sampling_radix.comp"
            "kIntegerSamplingRadix${SAMPLING_RADIX_PHASE}DirectSpv"
            "${VULKAN_SHADER_GEN_DIR}/integer_sampling_radix_${SAMPLING_RADIX_PHASE}_direct.spv.hpp"
            "-DVULFORMER_RADIX_PHASE=${SAMPLING_RADIX_PHASE}"
            "-DVULFORMER_FIXED_STORAGE_DIRECT=1"
            "-DVULFORMER_FIXED_STORAGE_PRIMARY=1")
        embed_shader_variant(
            "src/libvulformer/shaders/integer_sampling_radix.comp"
            "kIntegerSamplingRadix${SAMPLING_RADIX_PHASE}Spv"
            "${VULKAN_SHADER_GEN_DIR}/integer_sampling_radix_${SAMPLING_RADIX_PHASE}.spv.hpp"
            "-DVULFORMER_RADIX_PHASE=${SAMPLING_RADIX_PHASE}"
            "-DVULFORMER_INVOCATION_OPERANDS=1"
            "-DVULFORMER_FIXED_STORAGE_TABLE=1"
            "-DVULFORMER_FIXED_STORAGE_PRIMARY=1")
    endforeach()
    embed_shader_variant(
        "src/libvulformer/shaders/integer_sampling_mass.comp"
        "kIntegerSamplingMassDirectSpv"
        "${VULKAN_SHADER_GEN_DIR}/integer_sampling_mass_direct.spv.hpp"
        "-DVULFORMER_FIXED_STORAGE_DIRECT=1"
        "-DVULFORMER_FIXED_STORAGE_PRIMARY=1"
    )
    embed_shader_variant(
        "src/libvulformer/shaders/integer_sampling_mass.comp"
        "kIntegerSamplingMassSpv"
        "${VULKAN_SHADER_GEN_DIR}/integer_sampling_mass.spv.hpp"
        "-DVULFORMER_INVOCATION_OPERANDS=1"
        "-DVULFORMER_FIXED_STORAGE_TABLE=1"
        "-DVULFORMER_FIXED_STORAGE_PRIMARY=1"
    )
    embed_shader(
        "src/libvulformer/shaders/parallel_residual_fp32.comp"
        "kParallelResidualFp32Spv"
        "${VULKAN_SHADER_GEN_DIR}/parallel_residual_fp32.spv.hpp")
    embed_shader(
        "src/libvulformer/shaders/qwen4_sparse_attention_summary.comp"
        "kQwen4SparseAttentionSummarySpv"
        "${VULKAN_SHADER_GEN_DIR}/qwen4_sparse_attention_summary.spv.hpp")
    embed_shader_variant(
        "src/libvulformer/shaders/paged_attention_reduce_fp32.comp"
        "kQwen4SparseAttentionReduceSpv"
        "${VULKAN_SHADER_GEN_DIR}/qwen4_sparse_attention_reduce.spv.hpp"
        "-DVULFORMER_FIXED_STORAGE_PRIMARY=1" "-DVULFORMER_SPARSE_REDUCTION=1")
    embed_shader(
        "src/libvulformer/shaders/qwen4_indexer_norm_rope.comp"
        "kQwen4IndexerNormRopeSpv"
        "${VULKAN_SHADER_GEN_DIR}/qwen4_indexer_norm_rope.spv.hpp")
    foreach(QWEN4_INDEXER_STAGE RANGE 0 2)
        embed_shader_variant(
            "src/libvulformer/shaders/qwen4_sparse_indexer_fp32.comp"
            "kQwen4SparseIndexer${QWEN4_INDEXER_STAGE}Spv"
            "${VULKAN_SHADER_GEN_DIR}/qwen4_sparse_indexer_${QWEN4_INDEXER_STAGE}.spv.hpp"
            "-DQWEN4_INDEXER_STAGE=${QWEN4_INDEXER_STAGE}")
    endforeach()
    embed_shader_variant(
        "src/libvulformer/shaders/qwen4_sparse_indexer_fp32.comp"
        "kQwen4SparseIndexerCheckpointSpv"
        "${VULKAN_SHADER_GEN_DIR}/qwen4_sparse_indexer_checkpoint.spv.hpp"
        "-DQWEN4_INDEXER_STAGE=0" "-DVULFORMER_HISTORY_CHECKPOINTS=1")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/qwen4_sparse_indexer_checkpoint.spv.hpp")
    foreach(GATED_DELTA_OPERATION IN ITEMS Gates Conv1d Rule)
        string(TOLOWER "${GATED_DELTA_OPERATION}" GATED_DELTA_FILE)
        embed_shader(
            "src/libvulformer/shaders/gated_delta_${GATED_DELTA_FILE}_fp32.comp"
            "kGatedDelta${GATED_DELTA_OPERATION}Fp32Spv"
            "${VULKAN_SHADER_GEN_DIR}/gated_delta_${GATED_DELTA_FILE}_fp32.spv.hpp")
        if(NOT GATED_DELTA_OPERATION STREQUAL "Gates")
            embed_shader_variant(
                "src/libvulformer/shaders/gated_delta_${GATED_DELTA_FILE}_fp32.comp"
                "kGatedDelta${GATED_DELTA_OPERATION}CheckpointSpv"
                "${VULKAN_SHADER_GEN_DIR}/gated_delta_${GATED_DELTA_FILE}_checkpoint.spv.hpp"
                "-DVULFORMER_HISTORY_CHECKPOINTS=1")
            list(APPEND VULKAN_GEN_HEADERS
                "${VULKAN_SHADER_GEN_DIR}/gated_delta_${GATED_DELTA_FILE}_checkpoint.spv.hpp")
        endif()
    endforeach()
    embed_shader_variant(
        "src/libvulformer/shaders/integer_sampling_cdf.comp"
        "kIntegerSamplingCdfDirectSpv"
        "${VULKAN_SHADER_GEN_DIR}/integer_sampling_cdf_direct.spv.hpp"
        "-DVULFORMER_FIXED_STORAGE_DIRECT=1"
        "-DVULFORMER_FIXED_STORAGE_PRIMARY=1"
    )
    embed_shader_variant(
        "src/libvulformer/shaders/integer_sampling_cdf.comp"
        "kIntegerSamplingCdfSpv"
        "${VULKAN_SHADER_GEN_DIR}/integer_sampling_cdf.spv.hpp"
        "-DVULFORMER_INVOCATION_OPERANDS=1"
        "-DVULFORMER_FIXED_STORAGE_TABLE=1"
        "-DVULFORMER_FIXED_STORAGE_PRIMARY=1"
    )
    embed_shader_variant(
        "src/libvulformer/shaders/argmax_fp32.comp"
        "kArgmaxSamplingDirectSpv"
        "${VULKAN_SHADER_GEN_DIR}/argmax_sampling_direct.spv.hpp"
        "-DVULFORMER_SAMPLING_MASK=1"
        "-DVULFORMER_FIXED_STORAGE_DIRECT=1"
        "-DVULFORMER_FIXED_STORAGE_PRIMARY=1"
    )
    embed_shader_variant(
        "src/libvulformer/shaders/argmax_fp32.comp"
        "kArgmaxSamplingSpv"
        "${VULKAN_SHADER_GEN_DIR}/argmax_sampling.spv.hpp"
        "-DVULFORMER_SAMPLING_MASK=1"
        "-DVULFORMER_INVOCATION_OPERANDS=1"
        "-DVULFORMER_FIXED_STORAGE_TABLE=1"
        "-DVULFORMER_FIXED_STORAGE_PRIMARY=1"
    )
    embed_shader_variant(
        "src/libvulformer/shaders/argmax_fp32.comp"
        "kArgmaxFixedDirectFp32Spv"
        "${VULKAN_SHADER_GEN_DIR}/argmax_fixed_direct_fp32.spv.hpp"
        "-DVULFORMER_FIXED_STORAGE_DIRECT=1"
        "-DVULFORMER_FIXED_STORAGE_PRIMARY=1"
    )
    embed_shader_variant(
        "src/libvulformer/shaders/argmax_fp32.comp"
        "kArgmaxFiniteDirectSpv"
        "${VULKAN_SHADER_GEN_DIR}/argmax_finite_direct.spv.hpp"
        "-DVULFORMER_FINITE_ARGMAX=1"
        "-DVULFORMER_FIXED_STORAGE_DIRECT=1"
        "-DVULFORMER_FIXED_STORAGE_PRIMARY=1"
    )
    embed_shader_variant(
        "src/libvulformer/shaders/argmax_fp32.comp"
        "kArgmaxFixedFp32Spv"
        "${VULKAN_SHADER_GEN_DIR}/argmax_fixed_fp32.spv.hpp"
        "-DVULFORMER_INVOCATION_OPERANDS=1"
        "-DVULFORMER_FIXED_STORAGE_TABLE=1"
        "-DVULFORMER_FIXED_STORAGE_PRIMARY=1"
    )
    embed_shader_variant(
        "src/libvulformer/shaders/paged_kv_encode_block.comp"
        "kPagedKvEncodeBlockFixedSpv"
        "${VULKAN_SHADER_GEN_DIR}/paged_kv_encode_block_fixed.spv.hpp"
        "-DVULFORMER_FIXED_STORAGE_PRIMARY=1"
    )
    embed_shader_variant(
        "src/libvulformer/shaders/paged_kv_encode_block.comp"
        "kPagedKvEncodeBlockArgumentsSpv"
        "${VULKAN_SHADER_GEN_DIR}/paged_kv_encode_block_arguments.spv.hpp"
        "-DVULFORMER_FIXED_STORAGE_PRIMARY=1"
        "-DVULFORMER_CANDIDATE_ARGUMENTS=1"
    )
    foreach(KV_CANDIDATE_STORAGE RANGE 1 3)
        embed_shader_variant(
            "src/libvulformer/shaders/elementwise_unary_fp32.comp"
            "kKvCandidateUnary${KV_CANDIDATE_STORAGE}Spv"
            "${VULKAN_SHADER_GEN_DIR}/kv_candidate_unary_${KV_CANDIDATE_STORAGE}.spv.hpp"
            "-DVULFORMER_INPUT_STORAGE=${KV_CANDIDATE_STORAGE}"
            "-DVULFORMER_OUTPUT_STORAGE=0"
            "-DVULFORMER_COMPUTATION_MODE=0"
            "-DVULFORMER_FIXED_STORAGE_PRIMARY=1"
            "-DVULFORMER_FIXED_STORAGE_TABLE=1"
            "-DVULFORMER_INVOCATION_OPERANDS=1"
            "-DVULFORMER_CANDIDATE_ARGUMENTS=1"
        )
    endforeach()
    embed_shader_variant(
        "src/libvulformer/shaders/paged_attention_summary_fp32.comp"
        "kM19_2PagedAttentionSummaryFp32Spv"
        "${VULKAN_SHADER_GEN_DIR}/m19_2_paged_attention_summary_fp32.spv.hpp"
        "-DVULFORMER_FIXED_STORAGE_PRIMARY=1"
    )
    embed_shader_variant(
        "src/libvulformer/shaders/paged_attention_fused_fp32.comp"
        "kPagedAttentionFusedFp32Spv"
        "${VULKAN_SHADER_GEN_DIR}/paged_attention_fused_fp32.spv.hpp"
        --target-env vulkan1.1
    )
    embed_shader_variant(
        "src/libvulformer/shaders/paged_attention_decode_block_fp32.comp"
        "kPagedAttentionDecodeBlockFp32Spv"
        "${VULKAN_SHADER_GEN_DIR}/paged_attention_decode_block_fp32.spv.hpp"
        --target-env vulkan1.1
    )
    embed_shader_variant(
        "src/libvulformer/shaders/paged_attention_decode_block_fp32.comp"
        "kPagedAttentionDecodeBlockFixedFp32Spv"
        "${VULKAN_SHADER_GEN_DIR}/paged_attention_decode_block_fixed_fp32.spv.hpp"
        "-DVULFORMER_FIXED_STORAGE_PRIMARY=1"
        --target-env vulkan1.1
    )
    embed_shader_variant(
        "src/libvulformer/shaders/paged_attention_reduce_fp32.comp"
        "kPagedAttentionReduceFixedFp32Spv"
        "${VULKAN_SHADER_GEN_DIR}/paged_attention_reduce_fixed_fp32.spv.hpp"
        "-DVULFORMER_FIXED_STORAGE_PRIMARY=1"
        --target-env vulkan1.1
    )
    embed_shader_variant(
        "src/libvulformer/shaders/paged_attention_decode_cohort_fp32.comp"
        "kPagedAttentionDecodeCohortFp32Spv"
        "${VULKAN_SHADER_GEN_DIR}/paged_attention_decode_cohort_fp32.spv.hpp"
        --target-env vulkan1.1
    )
    embed_shader_variant(
        "src/libvulformer/shaders/paged_attention_decode_cohort_fp32.comp"
        "kPagedAttentionDecodeCohortFixedFp32Spv"
        "${VULKAN_SHADER_GEN_DIR}/paged_attention_decode_cohort_fixed_fp32.spv.hpp"
        "-DVULFORMER_FIXED_STORAGE_PRIMARY=1"
        --target-env vulkan1.1
    )
    embed_shader_variant(
        "src/libvulformer/shaders/paged_attention_compiled_decode_cohort_correctness_fp32.comp"
        "kPagedAttentionCompiledDecodeCohortCorrectnessFp32Spv"
        "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_correctness_fp32.spv.hpp"
        --target-env vulkan1.1
    )
    embed_shader_variant(
        "src/libvulformer/shaders/paged_attention_compiled_decode_cohort_correctness_fp32.comp"
        "kPagedAttentionCompiledDecodeCohortFixedCorrectnessFp32Spv"
        "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_fixed_correctness_fp32.spv.hpp"
        --target-env vulkan1.1 -DVULFORMER_FIXED_STORAGE_PRIMARY=1
    )
    embed_shader_variant(
        "src/libvulformer/shaders/paged_attention_compiled_decode_cohort_fp32.comp"
        "kPagedAttentionCompiledDecodeCohortFixedFp32Spv"
        "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_fixed_fp32.spv.hpp"
        --target-env vulkan1.1 -DVULFORMER_FIXED_STORAGE_PRIMARY=1
    )
    embed_shader_variant(
        "src/libvulformer/shaders/paged_attention_compiled_prefill_tiled_fp32.comp"
        "kPagedAttentionCompiledPrefillTiledFp32Spv"
        "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_prefill_tiled_fp32.spv.hpp"
        --target-env vulkan1.1
    )
    embed_shader_variant(
        "src/libvulformer/shaders/paged_attention_compiled_prefill_matrix_fp32.comp"
        "kPagedAttentionCompiledPrefillMatrixFp32Spv"
        "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_prefill_matrix_fp32.spv.hpp"
        --target-env vulkan1.3
    )
    embed_shader_variant(
        "src/libvulformer/shaders/paged_attention_compiled_decode_write_fp32.comp"
        "kPagedAttentionCompiledDecodeWriteFixedFp32Spv"
        "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_write_fixed_fp32.spv.hpp"
        --target-env vulkan1.1 -DVULFORMER_FIXED_STORAGE_PRIMARY=1
    )
    # Fixed serving pointers retain the selected activation width. The
    # generic compiled reader/writer must cover reduced performance storage
    # as well as Float32; BF16 native and fallback share the same bit layout.
    foreach(DMC_ATTENTION_STORAGE IN ITEMS 1 2)
        if(DMC_ATTENTION_STORAGE EQUAL 1)
            set(DMC_ATTENTION_SUFFIX "Fp16")
            set(DMC_ATTENTION_FILE_SUFFIX "fp16")
        else()
            set(DMC_ATTENTION_SUFFIX "Bf16")
            set(DMC_ATTENTION_FILE_SUFFIX "bf16")
        endif()
        embed_shader_variant(
            "src/libvulformer/shaders/paged_attention_compiled_decode_cohort_fp32.comp"
            "kPagedAttentionCompiledDecodeCohortFixed${DMC_ATTENTION_SUFFIX}Spv"
            "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_fixed_${DMC_ATTENTION_FILE_SUFFIX}.spv.hpp"
            --target-env vulkan1.1 -DVULFORMER_FIXED_STORAGE_PRIMARY=1
            "-DVULFORMER_INPUT_STORAGE=${DMC_ATTENTION_STORAGE}"
        )
        list(APPEND VULKAN_GEN_HEADERS
            "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_fixed_${DMC_ATTENTION_FILE_SUFFIX}.spv.hpp")
        embed_shader_variant(
            "src/libvulformer/shaders/paged_attention_compiled_decode_write_fp32.comp"
            "kPagedAttentionCompiledDecodeWriteFixed${DMC_ATTENTION_SUFFIX}Spv"
            "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_write_fixed_${DMC_ATTENTION_FILE_SUFFIX}.spv.hpp"
            --target-env vulkan1.1 -DVULFORMER_FIXED_STORAGE_PRIMARY=1
            "-DVULFORMER_INPUT_STORAGE=${DMC_ATTENTION_STORAGE}"
        )
        list(APPEND VULKAN_GEN_HEADERS
            "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_write_fixed_${DMC_ATTENTION_FILE_SUFFIX}.spv.hpp")
        # Encoded KV retains the selected query/candidate storage width.
        foreach(DMC_ATTENTION_OPERATION IN ITEMS cohort write)
            if(DMC_ATTENTION_OPERATION STREQUAL "cohort")
                set(DMC_ATTENTION_OPERATION_SYMBOL "Cohort")
            else()
                set(DMC_ATTENTION_OPERATION_SYMBOL "Write")
            endif()
            embed_shader_variant(
                "src/libvulformer/shaders/paged_attention_compiled_decode_${DMC_ATTENTION_OPERATION}_fp32.comp"
                "kPagedAttentionCompiledDecode${DMC_ATTENTION_OPERATION_SYMBOL}FixedEncoded${DMC_ATTENTION_SUFFIX}Spv"
                "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_${DMC_ATTENTION_OPERATION}_fixed_encoded_${DMC_ATTENTION_FILE_SUFFIX}.spv.hpp"
                --target-env vulkan1.1 -DVULFORMER_FIXED_STORAGE_PRIMARY=1
                -DVULFORMER_ENCODED_KV=1
                "-DVULFORMER_INPUT_STORAGE=${DMC_ATTENTION_STORAGE}"
            )
            list(APPEND VULKAN_GEN_HEADERS
                "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_${DMC_ATTENTION_OPERATION}_fixed_encoded_${DMC_ATTENTION_FILE_SUFFIX}.spv.hpp")
        endforeach()
    endforeach()
    embed_shader_variant(
        "src/libvulformer/shaders/paged_attention_compiled_decode_cohort_correctness_fp32.comp"
        "kPagedAttentionCompiledDecodeCohortEncodedCorrectnessFp32Spv"
        "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_encoded_correctness_fp32.spv.hpp"
        --target-env vulkan1.1 -DVULFORMER_ENCODED_KV=1
    )
    embed_shader_variant(
        "src/libvulformer/shaders/paged_attention_compiled_decode_cohort_correctness_fp32.comp"
        "kPagedAttentionCompiledDecodeCohortFixedEncodedCorrectnessFp32Spv"
        "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_fixed_encoded_correctness_fp32.spv.hpp"
        --target-env vulkan1.1 -DVULFORMER_ENCODED_KV=1 -DVULFORMER_FIXED_STORAGE_PRIMARY=1
    )
    embed_shader_variant(
        "src/libvulformer/shaders/paged_attention_compiled_decode_cohort_fp32.comp"
        "kPagedAttentionCompiledDecodeCohortEncodedFp32Spv"
        "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_encoded_fp32.spv.hpp"
        --target-env vulkan1.1 -DVULFORMER_ENCODED_KV=1
    )
    embed_shader_variant(
        "src/libvulformer/shaders/paged_attention_compiled_decode_cohort_fp32.comp"
        "kPagedAttentionCompiledDecodeCohortFixedEncodedFp32Spv"
        "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_fixed_encoded_fp32.spv.hpp"
        --target-env vulkan1.1 -DVULFORMER_ENCODED_KV=1 -DVULFORMER_FIXED_STORAGE_PRIMARY=1
    )
    embed_shader_variant(
        "src/libvulformer/shaders/paged_attention_compiled_decode_cohort_fp32.comp"
        "kPagedAttentionCompiledDecodeCohortSplitFp32Spv"
        "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_split_fp32.spv.hpp"
        --target-env vulkan1.1 -DVULFORMER_SPLIT=1
    )
    embed_shader_variant(
        "src/libvulformer/shaders/paged_attention_compiled_decode_cohort_fp32.comp"
        "kPagedAttentionCompiledDecodeCohortFixedSplitFp32Spv"
        "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_fixed_split_fp32.spv.hpp"
        --target-env vulkan1.1 -DVULFORMER_SPLIT=1 -DVULFORMER_FIXED_STORAGE_PRIMARY=1
    )
    embed_shader_variant(
        "src/libvulformer/shaders/paged_attention_compiled_decode_cohort_fp32.comp"
        "kPagedAttentionCompiledDecodeCohortEncodedSplitFp32Spv"
        "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_encoded_split_fp32.spv.hpp"
        --target-env vulkan1.1 -DVULFORMER_ENCODED_KV=1 -DVULFORMER_SPLIT=1
    )
    embed_shader_variant(
        "src/libvulformer/shaders/paged_attention_compiled_decode_cohort_fp32.comp"
        "kPagedAttentionCompiledDecodeCohortFixedEncodedSplitFp32Spv"
        "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_fixed_encoded_split_fp32.spv.hpp"
        --target-env vulkan1.1 -DVULFORMER_ENCODED_KV=1 -DVULFORMER_SPLIT=1
        -DVULFORMER_FIXED_STORAGE_PRIMARY=1
    )
    embed_shader_variant(
        "src/libvulformer/shaders/paged_attention_compiled_decode_split_reduce.comp"
        "kPagedAttentionCompiledDecodeSplitReduceSpv"
        "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_split_reduce.spv.hpp"
        --target-env vulkan1.1 -DVULFORMER_SPLIT=1
    )
    embed_shader_variant(
        "src/libvulformer/shaders/paged_attention_compiled_decode_split_reduce.comp"
        "kPagedAttentionCompiledDecodeFixedSplitReduceSpv"
        "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_fixed_split_reduce.spv.hpp"
        --target-env vulkan1.1 -DVULFORMER_SPLIT=1 -DVULFORMER_FIXED_STORAGE_PRIMARY=1
    )
    embed_shader_variant(
        "src/libvulformer/shaders/paged_attention_compiled_decode_cohort_fp32.comp"
        "kPagedAttentionCompiledDecodeCohortEncodedQ10Fp32Spv"
        "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_encoded_q10_fp32.spv.hpp"
        --target-env vulkan1.1 -DVULFORMER_ENCODED_KV=1
        -DVULFORMER_STATIC_KV_FORMAT=2
    )
    embed_shader_variant(
        "src/libvulformer/shaders/paged_attention_compiled_decode_cohort_fp32.comp"
        "kPagedAttentionCompiledDecodeCohortFixedEncodedQ10Fp32Spv"
        "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_fixed_encoded_q10_fp32.spv.hpp"
        --target-env vulkan1.1 -DVULFORMER_ENCODED_KV=1
        -DVULFORMER_STATIC_KV_FORMAT=2 -DVULFORMER_FIXED_STORAGE_PRIMARY=1
    )
    embed_shader_variant(
        "src/libvulformer/shaders/paged_attention_compiled_decode_cohort_fp32.comp"
        "kPagedAttentionCompiledDecodeCohortEncodedQ8IntDotSpv"
        "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_encoded_q8_intdot.spv.hpp"
        --target-env vulkan1.2 -DVULFORMER_ENCODED_KV=1
        -DVULFORMER_STATIC_KV_FORMAT=1 -DVULFORMER_PACKED_SCORE=8
    )
    embed_shader_variant(
        "src/libvulformer/shaders/paged_attention_compiled_decode_cohort_fp32.comp"
        "kPagedAttentionCompiledDecodeCohortFixedEncodedQ8IntDotSpv"
        "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_fixed_encoded_q8_intdot.spv.hpp"
        --target-env vulkan1.2 -DVULFORMER_ENCODED_KV=1
        -DVULFORMER_STATIC_KV_FORMAT=1 -DVULFORMER_PACKED_SCORE=8
        -DVULFORMER_FIXED_STORAGE_PRIMARY=1
    )
    embed_shader_variant(
        "src/libvulformer/shaders/paged_attention_compiled_decode_cohort_fp32.comp"
        "kPagedAttentionCompiledDecodeCohortEncodedQ10IntDotSpv"
        "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_encoded_q10_intdot.spv.hpp"
        --target-env vulkan1.2 -DVULFORMER_ENCODED_KV=1
        -DVULFORMER_STATIC_KV_FORMAT=2 -DVULFORMER_PACKED_SCORE=10
    )
    embed_shader_variant(
        "src/libvulformer/shaders/paged_attention_compiled_decode_cohort_fp32.comp"
        "kPagedAttentionCompiledDecodeCohortFixedEncodedQ10IntDotSpv"
        "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_fixed_encoded_q10_intdot.spv.hpp"
        --target-env vulkan1.2 -DVULFORMER_ENCODED_KV=1
        -DVULFORMER_STATIC_KV_FORMAT=2 -DVULFORMER_PACKED_SCORE=10
        -DVULFORMER_FIXED_STORAGE_PRIMARY=1
    )
    embed_shader_variant(
        "src/libvulformer/shaders/paged_attention_compiled_decode_cohort_fp32.comp"
        "kPagedAttentionCompiledDecodeCohortFixedEncodedQ8IntDotGenericSplitSpv"
        "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_fixed_encoded_q8_intdot_generic_split.spv.hpp"
        --target-env vulkan1.2 -DVULFORMER_ENCODED_KV=1
        -DVULFORMER_STATIC_KV_FORMAT=1 -DVULFORMER_PACKED_SCORE=8
        -DVULFORMER_SPLIT=1 -DVULFORMER_FIXED_STORAGE_PRIMARY=1
    )
    embed_shader_variant(
        "src/libvulformer/shaders/paged_attention_compiled_decode_cohort_fp32.comp"
        "kPagedAttentionCompiledDecodeCohortFixedEncodedQ10IntDotGenericSplitSpv"
        "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_fixed_encoded_q10_intdot_generic_split.spv.hpp"
        --target-env vulkan1.2 -DVULFORMER_ENCODED_KV=1
        -DVULFORMER_STATIC_KV_FORMAT=2 -DVULFORMER_PACKED_SCORE=10
        -DVULFORMER_SPLIT=1 -DVULFORMER_FIXED_STORAGE_PRIMARY=1
    )
    embed_shader_variant(
        "src/libvulformer/shaders/paged_attention_compiled_decode_cohort_fp32.comp"
        "kGemma4MtpCommittedQ10Spv"
        "${VULKAN_SHADER_GEN_DIR}/gemma4_mtp_committed_q10.spv.hpp"
        --target-env vulkan1.2 -DVULFORMER_ENCODED_KV=1
        -DVULFORMER_STATIC_KV_FORMAT=2 -DVULFORMER_PACKED_SCORE=10
        -DVULFORMER_FIXED_STORAGE_PRIMARY=1 -DVULFORMER_ATTENTION_NO_SINK=1
    )
    embed_shader_variant(
        "src/libvulformer/shaders/paged_attention_compiled_decode_cohort_fp32.comp"
        "kGemma4MtpCommittedQ10SplitSpv"
        "${VULKAN_SHADER_GEN_DIR}/gemma4_mtp_committed_q10_split.spv.hpp"
        --target-env vulkan1.2 -DVULFORMER_ENCODED_KV=1
        -DVULFORMER_STATIC_KV_FORMAT=2 -DVULFORMER_PACKED_SCORE=10
        -DVULFORMER_FIXED_STORAGE_PRIMARY=1 -DVULFORMER_ATTENTION_NO_SINK=1
        -DVULFORMER_SPLIT=1
    )
    embed_shader_variant(
        "src/libvulformer/shaders/paged_attention_compiled_decode_cohort_intdot_split.comp"
        "kPagedAttentionCompiledDecodeCohortQ8IntDotSplitSpv"
        "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_q8_intdot_split.spv.hpp"
        --target-env vulkan1.2 -DVULFORMER_INTDOT_BITS=8
    )
    embed_shader_variant(
        "src/libvulformer/shaders/paged_attention_compiled_decode_cohort_intdot_split.comp"
        "kPagedAttentionCompiledDecodeCohortFixedQ8IntDotSplitSpv"
        "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_fixed_q8_intdot_split.spv.hpp"
        --target-env vulkan1.2 -DVULFORMER_INTDOT_BITS=8
        -DVULFORMER_FIXED_STORAGE_PRIMARY=1
    )
    embed_shader_variant(
        "src/libvulformer/shaders/paged_attention_compiled_decode_cohort_intdot_split.comp"
        "kPagedAttentionCompiledDecodeCohortQ10IntDotSplitSpv"
        "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_q10_intdot_split.spv.hpp"
        --target-env vulkan1.2 -DVULFORMER_INTDOT_BITS=10
    )
    embed_shader_variant(
        "src/libvulformer/shaders/paged_attention_compiled_decode_cohort_intdot_split.comp"
        "kPagedAttentionCompiledDecodeCohortFixedQ10IntDotSplitSpv"
        "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_fixed_q10_intdot_split.spv.hpp"
        --target-env vulkan1.2 -DVULFORMER_INTDOT_BITS=10
        -DVULFORMER_FIXED_STORAGE_PRIMARY=1
    )
    embed_shader_variant(
        "src/libvulformer/shaders/paged_attention_compiled_decode_cohort_intdot_split.comp"
        "kPagedAttentionCompiledDecodeCohortQ8ScalarTileSpv"
        "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_q8_scalar_tile.spv.hpp"
        --target-env vulkan1.3 -DVULFORMER_INTDOT_BITS=8
        -DVULFORMER_MATRIX2_SCALAR_CONTROL=1
    )
    embed_shader_variant(
        "src/libvulformer/shaders/paged_attention_compiled_decode_cohort_intdot_split.comp"
        "kPagedAttentionCompiledDecodeCohortFixedQ8ScalarTileSpv"
        "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_fixed_q8_scalar_tile.spv.hpp"
        --target-env vulkan1.3 -DVULFORMER_INTDOT_BITS=8
        -DVULFORMER_MATRIX2_SCALAR_CONTROL=1
        -DVULFORMER_FIXED_STORAGE_PRIMARY=1
    )
    embed_shader_variant(
        "src/libvulformer/shaders/paged_attention_compiled_decode_cohort_llama_q8.comp"
        "kPagedAttentionCompiledDecodeCohortLlamaQ8Spv"
        "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_llama_q8.spv.hpp"
        --target-env vulkan1.2
    )
    embed_shader_variant(
        "src/libvulformer/shaders/paged_attention_compiled_decode_cohort_llama_q8.comp"
        "kPagedAttentionCompiledDecodeCohortFixedLlamaQ8Spv"
        "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_fixed_llama_q8.spv.hpp"
        --target-env vulkan1.2 -DVULFORMER_FIXED_STORAGE_PRIMARY=1
    )
    embed_shader_variant(
        "src/libvulformer/shaders/paged_attention_compiled_decode_cohort_llama_q8.comp"
        "kPagedAttentionCompiledDecodeCohortLlamaQ10Spv"
        "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_llama_q10.spv.hpp"
        --target-env vulkan1.2 -DVULFORMER_PORT_Q10=1
    )
    embed_shader_variant(
        "src/libvulformer/shaders/paged_attention_compiled_decode_cohort_llama_q8.comp"
        "kPagedAttentionCompiledDecodeCohortFixedLlamaQ10Spv"
        "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_fixed_llama_q10.spv.hpp"
        --target-env vulkan1.2 -DVULFORMER_PORT_Q10=1
        -DVULFORMER_FIXED_STORAGE_PRIMARY=1
    )
    embed_shader_variant(
        "src/libvulformer/shaders/paged_attention_compiled_decode_cohort_nv2_encoded.comp"
        "kPagedAttentionCompiledDecodeCohortNv2Q10Spv"
        "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_nv2_q10.spv.hpp"
        --target-env vulkan1.3
    )
    embed_shader_variant(
        "src/libvulformer/shaders/paged_attention_compiled_decode_cohort_nv2_encoded.comp"
        "kPagedAttentionCompiledDecodeCohortFixedNv2Q10Spv"
        "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_fixed_nv2_q10.spv.hpp"
        --target-env vulkan1.3 -DVULFORMER_FIXED_STORAGE_PRIMARY=1
    )
    embed_shader_variant(
        "src/libvulformer/shaders/paged_attention_compiled_decode_cohort_nv2_encoded.comp"
        "kPagedAttentionCompiledDecodeCohortNv2Q8Spv"
        "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_nv2_q8.spv.hpp"
        --target-env vulkan1.3 -DVULFORMER_NV_Q8=1
    )
    embed_shader_variant(
        "src/libvulformer/shaders/paged_attention_compiled_decode_cohort_nv2_encoded.comp"
        "kPagedAttentionCompiledDecodeCohortNv2Q8SplitSpv"
        "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_nv2_q8_split.spv.hpp"
        --target-env vulkan1.3 -DVULFORMER_NV_Q8=1
        -DVULFORMER_NV_Q8_SPLIT=1
    )
    embed_shader_variant(
        "src/libvulformer/shaders/paged_attention_compiled_decode_cohort_nv2_encoded.comp"
        "kPagedAttentionCompiledDecodeCohortNv2Q8Split256Spv"
        "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_nv2_q8_split256.spv.hpp"
        --target-env vulkan1.3 -DVULFORMER_NV_Q8=1
        -DVULFORMER_NV_Q8_SPLIT=1 -DVULFORMER_NV_THREADS_256=1
    )
    embed_shader_variant(
        "src/libvulformer/shaders/paged_attention_compiled_decode_cohort_nv2_encoded.comp"
        "kPagedAttentionCompiledDecodeCohortFixedNv2Q8Split256Spv"
        "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_fixed_nv2_q8_split256.spv.hpp"
        --target-env vulkan1.3 -DVULFORMER_NV_Q8=1
        -DVULFORMER_NV_Q8_SPLIT=1 -DVULFORMER_NV_THREADS_256=1
        -DVULFORMER_FIXED_STORAGE_PRIMARY=1
    )
    embed_shader_variant(
        "src/libvulformer/shaders/paged_attention_compiled_decode_cohort_nv2_encoded.comp"
        "kPagedAttentionCompiledDecodeCohortNv2Q8Long256Spv"
        "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_nv2_q8_long256.spv.hpp"
        --target-env vulkan1.3 -DVULFORMER_NV_Q8=1
        -DVULFORMER_NV_THREADS_256=1
    )
    embed_shader_variant(
        "src/libvulformer/shaders/paged_attention_compiled_decode_cohort_nv2_encoded.comp"
        "kPagedAttentionCompiledDecodeCohortFixedNv2Q8Long256Spv"
        "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_fixed_nv2_q8_long256.spv.hpp"
        --target-env vulkan1.3 -DVULFORMER_NV_Q8=1
        -DVULFORMER_NV_THREADS_256=1 -DVULFORMER_FIXED_STORAGE_PRIMARY=1
    )
    embed_shader_variant(
        "src/libvulformer/shaders/paged_attention_nv2_q8_split_reduce.comp"
        "kPagedAttentionNv2Q8SplitReduceSpv"
        "${VULKAN_SHADER_GEN_DIR}/paged_attention_nv2_q8_split_reduce.spv.hpp"
        --target-env vulkan1.3
    )
    embed_shader_variant(
        "src/libvulformer/shaders/paged_attention_nv2_q8_split_reduce.comp"
        "kPagedAttentionFixedNv2Q8SplitReduceSpv"
        "${VULKAN_SHADER_GEN_DIR}/paged_attention_fixed_nv2_q8_split_reduce.spv.hpp"
        --target-env vulkan1.3 -DVULFORMER_FIXED_STORAGE_PRIMARY=1
    )
    embed_shader_variant(
        "src/libvulformer/shaders/paged_attention_compiled_decode_write_fp32.comp"
        "kPagedAttentionCompiledDecodeWriteEncodedFp32Spv"
        "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_write_encoded_fp32.spv.hpp"
        --target-env vulkan1.1 -DVULFORMER_ENCODED_KV=1
    )
    embed_shader_variant(
        "src/libvulformer/shaders/paged_attention_compiled_decode_write_fp32.comp"
        "kPagedAttentionCompiledDecodeWriteFixedEncodedFp32Spv"
        "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_write_fixed_encoded_fp32.spv.hpp"
        --target-env vulkan1.1 -DVULFORMER_ENCODED_KV=1 -DVULFORMER_FIXED_STORAGE_PRIMARY=1
    )
    embed_shader_variant(
        "src/libvulformer/shaders/compact_mla_attention_summary_fp32.comp"
        "kCompactMlaAttentionSealedSummaryFp32Spv"
        "${VULKAN_SHADER_GEN_DIR}/compact_mla_attention_sealed_summary_fp32.spv.hpp"
        --target-env vulkan1.1 -DVULFORMER_FIXED_STORAGE_PRIMARY=1
    )
    embed_shader_variant(
        "src/libvulformer/shaders/paged_attention_reduce_fp32.comp"
        "kM19_2PagedAttentionReduceFp32Spv"
        "${VULKAN_SHADER_GEN_DIR}/m19_2_paged_attention_reduce_fp32.spv.hpp"
        "-DVULFORMER_FIXED_STORAGE_PRIMARY=1"
    )
    embed_shader(
        "src/libvulformer/shaders/rmsnorm_fp32.comp"
        "kM19RmsnormFp32Spv"
        "${VULKAN_SHADER_GEN_DIR}/m19_rmsnorm_fp32.spv.hpp"
    )
    embed_shader(
        "src/libvulformer/shaders/residual_add_fp32.comp"
        "kM19ResidualAddFp32Spv"
        "${VULKAN_SHADER_GEN_DIR}/m19_residual_add_fp32.spv.hpp"
    )

    embed_shader_variant(
        "src/libvulformer/shaders/residual_rmsnorm_fp32.comp"
        "kM19ResidualRmsnormFixedFp32Spv"
        "${VULKAN_SHADER_GEN_DIR}/m19_residual_rmsnorm_fixed_fp32.spv.hpp"
        "-DVULFORMER_FIXED_STORAGE_PRIMARY=1")


    embed_shader_variant(
        "src/libvulformer/shaders/silu_int16_input_convert.comp"
        "kSiluInt16InputConvertFixedSpv"
        "${VULKAN_SHADER_GEN_DIR}/silu_int16_input_convert_fixed.spv.hpp"
        "-DVULFORMER_FIXED_STORAGE_PRIMARY=1")
    embed_shader(
        "src/libvulformer/shaders/compact_mla_query_rope_fp32.comp"
        "kCompactMlaQueryRopeFp32Spv"
        "${VULKAN_SHADER_GEN_DIR}/compact_mla_query_rope_fp32.spv.hpp"
    )
    embed_shader(
        "src/libvulformer/shaders/token_embedding_gather_fp32.comp"
        "kM19TokenEmbeddingGatherFp32Spv"
        "${VULKAN_SHADER_GEN_DIR}/m19_token_embedding_gather_fp32.spv.hpp"
    )
    embed_shader(
        "src/libvulformer/shaders/token_embedding_gather_bf16.comp"
        "kM19TokenEmbeddingGatherBf16Spv"
        "${VULKAN_SHADER_GEN_DIR}/m19_token_embedding_gather_bf16.spv.hpp"
    )
    embed_shader(
        "src/libvulformer/shaders/a4_2_gpt_oss_swiglu_fp32.comp"
        "kA4_2GptOssSwiGluFp32Spv"
        "${VULKAN_SHADER_GEN_DIR}/a4_2_gpt_oss_swiglu_fp32.spv.hpp"
    )
    embed_shader(
        "src/libvulformer/shaders/f16_embedding_gather.comp"
        "kF16EmbeddingGatherSpv"
        "${VULKAN_SHADER_GEN_DIR}/f16_embedding_gather.spv.hpp"
    )
    embed_shader(
        "src/libvulformer/shaders/q4_0_embedding_gather.comp"
        "kQ4_0EmbeddingGatherSpv"
        "${VULKAN_SHADER_GEN_DIR}/q4_0_embedding_gather.spv.hpp"
    )
    embed_shader(
        "src/libvulformer/shaders/q5_1_embedding_gather.comp"
        "kQ5_1EmbeddingGatherSpv"
        "${VULKAN_SHADER_GEN_DIR}/q5_1_embedding_gather.spv.hpp"
    )
    embed_shader(
        "src/libvulformer/shaders/q8_0_embedding_gather.comp"
        "kQ8_0EmbeddingGatherSpv"
        "${VULKAN_SHADER_GEN_DIR}/q8_0_embedding_gather.spv.hpp"
    )
    embed_shader(
        "src/libvulformer/shaders/q5_0_embedding_gather.comp"
        "kQ5_0EmbeddingGatherSpv"
        "${VULKAN_SHADER_GEN_DIR}/q5_0_embedding_gather.spv.hpp"
    )
    embed_shader(
        "src/libvulformer/shaders/q4_k_embedding_gather.comp"
        "kQ4_KEmbeddingGatherSpv"
        "${VULKAN_SHADER_GEN_DIR}/q4_k_embedding_gather.spv.hpp"
    )
    embed_shader(
        "src/libvulformer/shaders/q5_k_embedding_gather.comp"
        "kQ5_KEmbeddingGatherSpv"
        "${VULKAN_SHADER_GEN_DIR}/q5_k_embedding_gather.spv.hpp"
    )
    embed_shader(
        "src/libvulformer/shaders/q3_k_embedding_gather.comp"
        "kQ3_KEmbeddingGatherSpv"
        "${VULKAN_SHADER_GEN_DIR}/q3_k_embedding_gather.spv.hpp"
    )
    foreach(IQ4_GATHER_FORMAT IN ITEMS iq4_nl iq4_xs)
        string(TOUPPER "${IQ4_GATHER_FORMAT}" IQ4_GATHER_SYMBOL)
        embed_shader(
            "src/libvulformer/shaders/${IQ4_GATHER_FORMAT}_embedding_gather.comp"
            "k${IQ4_GATHER_SYMBOL}EmbeddingGatherSpv"
            "${VULKAN_SHADER_GEN_DIR}/${IQ4_GATHER_FORMAT}_embedding_gather.spv.hpp")
    endforeach()
    embed_shader(
        "src/libvulformer/shaders/q6_k_embedding_gather.comp"
        "kQ6_KEmbeddingGatherSpv"
        "${VULKAN_SHADER_GEN_DIR}/q6_k_embedding_gather.spv.hpp"
    )

    # DTYPE4 compiles storage and computation choices ahead of time. Runtime
    # selection therefore never invokes a shader compiler or silently changes
    # either requested axis.
    set(DTYPE4_SHADER_INVENTORY
        "#pragma once\n#include <array>\n#include <cstdint>\n#include <span>\n")
    set(DTYPE4_VULKAN_GEN_HEADERS "")
    macro(embed_dtype4_shader_family SOURCE_FILE STEM INPUT_KIND OUTPUT_KIND)
        set(DTYPE4_FAMILY_SPANS "")
        foreach(DTYPE4_COMPUTATION RANGE 0 1)
            foreach(DTYPE4_STORAGE RANGE 0 3)
                if("${INPUT_KIND}" STREQUAL "selected")
                    set(DTYPE4_INPUT_STORAGE ${DTYPE4_STORAGE})
                else()
                    set(DTYPE4_INPUT_STORAGE 0)
                endif()
                if("${OUTPUT_KIND}" STREQUAL "selected")
                    set(DTYPE4_OUTPUT_STORAGE ${DTYPE4_STORAGE})
                else()
                    set(DTYPE4_OUTPUT_STORAGE 0)
                endif()
                set(DTYPE4_VAR
                    "kDtype4${STEM}C${DTYPE4_COMPUTATION}S${DTYPE4_STORAGE}Spv")
                set(DTYPE4_HEADER
                    "${VULKAN_SHADER_GEN_DIR}/dtype4_${STEM}_c${DTYPE4_COMPUTATION}_s${DTYPE4_STORAGE}.spv.hpp")
                embed_shader_variant(
                    "${SOURCE_FILE}" "${DTYPE4_VAR}" "${DTYPE4_HEADER}"
                    "-DVULFORMER_INPUT_STORAGE=${DTYPE4_INPUT_STORAGE}"
                    "-DVULFORMER_OUTPUT_STORAGE=${DTYPE4_OUTPUT_STORAGE}"
                    "-DVULFORMER_COMPUTATION_MODE=${DTYPE4_COMPUTATION}" ${ARGN})
                list(APPEND DTYPE4_VULKAN_GEN_HEADERS "${DTYPE4_HEADER}")
                string(APPEND DTYPE4_SHADER_INVENTORY
                    "#include \"shaders/dtype4_${STEM}_c${DTYPE4_COMPUTATION}_s${DTYPE4_STORAGE}.spv.hpp\"\n")
                string(APPEND DTYPE4_FAMILY_SPANS
                    "    std::span<const std::uint32_t>(${DTYPE4_VAR}),\n")
            endforeach()
        endforeach()
        string(APPEND DTYPE4_SHADER_INVENTORY
            "inline const std::array<std::span<const std::uint32_t>, 8> kDtype4${STEM}{{\n${DTYPE4_FAMILY_SPANS}}};\n")
    endmacro()

    embed_dtype4_shader_family(
        "src/libvulformer/shaders/paged_attention_summary_fp32.comp"
        PagedAttentionSummary selected f32)
    embed_dtype4_shader_family(
        "src/libvulformer/shaders/paged_attention_fused_fp32.comp"
        PagedAttentionFused selected f32)
    embed_dtype4_shader_family(
        "src/libvulformer/shaders/paged_attention_summary_fp32.comp"
        PagedAttentionEncodedSummary selected f32 -DVULFORMER_ENCODED_KV=1)
    embed_dtype4_shader_family(
        "src/libvulformer/shaders/paged_attention_fused_fp32.comp"
        PagedAttentionEncodedFused selected f32 -DVULFORMER_ENCODED_KV=1)
    embed_dtype4_shader_family(
        "src/libvulformer/shaders/paged_attention_summary_fp32.comp"
        PagedAttentionSealedSummary selected f32
        -DVULFORMER_FIXED_STORAGE_PRIMARY=1)
    embed_dtype4_shader_family(
        "src/libvulformer/shaders/paged_attention_fused_fp32.comp"
        PagedAttentionSealedFused selected f32
        -DVULFORMER_FIXED_STORAGE_PRIMARY=1)
    embed_dtype4_shader_family(
        "src/libvulformer/shaders/paged_attention_summary_fp32.comp"
        PagedAttentionEncodedSealedSummary selected f32
        -DVULFORMER_FIXED_STORAGE_PRIMARY=1 -DVULFORMER_ENCODED_KV=1)
    embed_dtype4_shader_family(
        "src/libvulformer/shaders/paged_attention_fused_fp32.comp"
        PagedAttentionEncodedSealedFused selected f32
        -DVULFORMER_FIXED_STORAGE_PRIMARY=1 -DVULFORMER_ENCODED_KV=1)
    embed_dtype4_shader_family(
        "src/libvulformer/shaders/paged_attention_summary_fp32.comp"
        PagedAttentionSealedRowBatchSummary selected f32
        -DVULFORMER_FIXED_STORAGE_PRIMARY=1
        -DVULFORMER_PREFILL_ROW_BATCH=1)
    embed_dtype4_shader_family(
        "src/libvulformer/shaders/paged_attention_fused_fp32.comp"
        PagedAttentionSealedRowBatchFused selected f32
        -DVULFORMER_FIXED_STORAGE_PRIMARY=1
        -DVULFORMER_PREFILL_ROW_BATCH=1)
    embed_dtype4_shader_family(
        "src/libvulformer/shaders/paged_attention_summary_fp32.comp"
        PagedAttentionEncodedSealedRowBatchSummary selected f32
        -DVULFORMER_FIXED_STORAGE_PRIMARY=1 -DVULFORMER_ENCODED_KV=1
        -DVULFORMER_PREFILL_ROW_BATCH=1)
    embed_dtype4_shader_family(
        "src/libvulformer/shaders/paged_attention_fused_fp32.comp"
        PagedAttentionEncodedSealedRowBatchFused selected f32
        -DVULFORMER_FIXED_STORAGE_PRIMARY=1 -DVULFORMER_ENCODED_KV=1
        -DVULFORMER_PREFILL_ROW_BATCH=1)


    embed_dtype4_shader_family(
        "src/libvulformer/shaders/paged_attention_compiled_decode_cohort_fp32.comp"
        PagedAttention selected f32)
    embed_dtype4_shader_family(
        "src/libvulformer/shaders/paged_attention_compiled_decode_write_fp32.comp"
        PagedAttentionWrite selected f32)

    embed_dtype4_shader_family(
        "src/libvulformer/shaders/rmsnorm_fp32.comp"
        "Rmsnorm" selected selected)
    embed_dtype4_shader_family(
        "src/libvulformer/shaders/rmsnorm_fp32.comp"
        "Rmsnorm_from_f32" float32 selected)
    foreach(DMC8_NORM_ABI IN ITEMS Invocation InvocationWindows)
        set(DMC8_NORM_FLAGS "-DVULFORMER_INVOCATION_OPERANDS=1")
        if(DMC8_NORM_ABI STREQUAL "InvocationWindows")
            list(APPEND DMC8_NORM_FLAGS "-DVULFORMER_INVOCATION_WINDOWS=1")
        endif()
        embed_dtype4_shader_family(
            "src/libvulformer/shaders/rmsnorm_fp32.comp"
            "Rmsnorm${DMC8_NORM_ABI}" selected selected ${DMC8_NORM_FLAGS})
        embed_dtype4_shader_family(
            "src/libvulformer/shaders/rmsnorm_fp32.comp"
            "Rmsnorm${DMC8_NORM_ABI}_from_f32" float32 selected ${DMC8_NORM_FLAGS})
    endforeach()
    foreach(EER_NORM_ADDRESS IN ITEMS Fixed FixedDirect)
        set(EER_NORM_FLAGS "-DVULFORMER_FIXED_STORAGE_PRIMARY=1")
        if(EER_NORM_ADDRESS STREQUAL "FixedDirect")
            list(APPEND EER_NORM_FLAGS "-DVULFORMER_FIXED_STORAGE_DIRECT=1")
        else()
            list(APPEND EER_NORM_FLAGS "-DVULFORMER_INVOCATION_OPERANDS=1"
                "-DVULFORMER_FIXED_STORAGE_TABLE=1")
        endif()
        embed_dtype4_shader_family(
            "src/libvulformer/shaders/rmsnorm_fp32.comp"
            "Rmsnorm${EER_NORM_ADDRESS}" selected selected ${EER_NORM_FLAGS})
        embed_dtype4_shader_family(
            "src/libvulformer/shaders/rmsnorm_fp32.comp"
            "Rmsnorm${EER_NORM_ADDRESS}_from_f32" float32 selected ${EER_NORM_FLAGS})
    endforeach()
    embed_dtype4_shader_family(
        "src/libvulformer/shaders/residual_add_fp32.comp"
        "ResidualAdd" selected selected)
    embed_dtype4_shader_family(
        "src/libvulformer/shaders/residual_add_fp32.comp"
        "ResidualAdd_rhs_f32" float32 selected)
    foreach(DMC8_RESIDUAL_ABI IN ITEMS Invocation InvocationWindows)
        set(DMC8_RESIDUAL_FLAGS "-DVULFORMER_INVOCATION_OPERANDS=1")
        if(DMC8_RESIDUAL_ABI STREQUAL "InvocationWindows")
            list(APPEND DMC8_RESIDUAL_FLAGS "-DVULFORMER_INVOCATION_WINDOWS=1")
        endif()
        embed_dtype4_shader_family(
            "src/libvulformer/shaders/residual_add_fp32.comp"
            "ResidualAdd${DMC8_RESIDUAL_ABI}" selected selected ${DMC8_RESIDUAL_FLAGS})
        embed_dtype4_shader_family(
            "src/libvulformer/shaders/residual_add_fp32.comp"
            "ResidualAdd${DMC8_RESIDUAL_ABI}_rhs_f32" float32 selected ${DMC8_RESIDUAL_FLAGS})
    endforeach()
    foreach(EER_RESIDUAL_ADDRESS IN ITEMS Fixed FixedDirect)
        set(EER_RESIDUAL_FLAGS "-DVULFORMER_FIXED_STORAGE_PRIMARY=1")
        if(EER_RESIDUAL_ADDRESS STREQUAL "FixedDirect")
            list(APPEND EER_RESIDUAL_FLAGS "-DVULFORMER_FIXED_STORAGE_DIRECT=1")
        else()
            list(APPEND EER_RESIDUAL_FLAGS "-DVULFORMER_INVOCATION_OPERANDS=1"
                "-DVULFORMER_FIXED_STORAGE_TABLE=1")
        endif()
        embed_dtype4_shader_family(
            "src/libvulformer/shaders/residual_add_fp32.comp"
            "ResidualAdd${EER_RESIDUAL_ADDRESS}" selected selected ${EER_RESIDUAL_FLAGS})
        embed_dtype4_shader_family(
            "src/libvulformer/shaders/residual_add_fp32.comp"
            "ResidualAdd${EER_RESIDUAL_ADDRESS}_rhs_f32" float32 selected ${EER_RESIDUAL_FLAGS})
    endforeach()
    embed_dtype4_shader_family(
        "src/libvulformer/shaders/elementwise_silu_mul_fp32.comp"
        "SiluMultiply" selected selected)
    embed_dtype4_shader_family(
        "src/libvulformer/shaders/elementwise_gelu_mul_fp32.comp"
        "GeluMultiply" selected selected)
    foreach(DMC8_GATED_KIND IN ITEMS SiluMultiply GeluMultiply ClippedSwiGlu)
        if(DMC8_GATED_KIND STREQUAL "SiluMultiply")
            set(DMC8_GATED_SOURCE "src/libvulformer/shaders/elementwise_silu_mul_fp32.comp")
        elseif(DMC8_GATED_KIND STREQUAL "GeluMultiply")
            set(DMC8_GATED_SOURCE "src/libvulformer/shaders/elementwise_gelu_mul_fp32.comp")
        else()
            set(DMC8_GATED_SOURCE "src/libvulformer/shaders/a4_2_gpt_oss_swiglu_fp32.comp")
        endif()
        embed_dtype4_shader_family("${DMC8_GATED_SOURCE}"
            "${DMC8_GATED_KIND}Invocation" selected selected
            "-DVULFORMER_INVOCATION_OPERANDS=1")
        embed_dtype4_shader_family("${DMC8_GATED_SOURCE}"
            "${DMC8_GATED_KIND}InvocationWindows" selected selected
            "-DVULFORMER_INVOCATION_OPERANDS=1" "-DVULFORMER_INVOCATION_WINDOWS=1")
        embed_dtype4_shader_family("${DMC8_GATED_SOURCE}"
            "${DMC8_GATED_KIND}Fixed" selected selected
            "-DVULFORMER_INVOCATION_OPERANDS=1"
            "-DVULFORMER_FIXED_STORAGE_TABLE=1"
            "-DVULFORMER_FIXED_STORAGE_PRIMARY=1")
        embed_dtype4_shader_family("${DMC8_GATED_SOURCE}"
            "${DMC8_GATED_KIND}FixedDirect" selected selected
            "-DVULFORMER_FIXED_STORAGE_DIRECT=1"
            "-DVULFORMER_FIXED_STORAGE_PRIMARY=1")
    endforeach()
    embed_dtype4_shader_family(
        "src/libvulformer/shaders/elementwise_unary_fp32.comp"
        "Unary" selected selected)
    embed_dtype4_shader_family(
        "src/libvulformer/shaders/elementwise_unary_fp32.comp"
        "Unary_to_f32" selected float32)
    embed_dtype4_shader_family(
        "src/libvulformer/shaders/elementwise_unary_fp32.comp"
        "Unary_from_f32" float32 selected)
    embed_dtype4_shader_family(
        "src/libvulformer/shaders/elementwise_unary_fp32.comp"
        "UnaryInvocation" selected selected "-DVULFORMER_INVOCATION_OPERANDS=1")
    embed_dtype4_shader_family(
        "src/libvulformer/shaders/elementwise_unary_fp32.comp"
        "UnaryInvocation_to_f32" selected float32 "-DVULFORMER_INVOCATION_OPERANDS=1")
    embed_dtype4_shader_family(
        "src/libvulformer/shaders/elementwise_unary_fp32.comp"
        "UnaryInvocation_from_f32" float32 selected "-DVULFORMER_INVOCATION_OPERANDS=1")
    foreach(EER_UNARY_ADDRESS IN ITEMS Fixed FixedDirect)
        set(EER_UNARY_FLAGS "-DVULFORMER_FIXED_STORAGE_PRIMARY=1")
        if(EER_UNARY_ADDRESS STREQUAL "FixedDirect")
            list(APPEND EER_UNARY_FLAGS "-DVULFORMER_FIXED_STORAGE_DIRECT=1")
        else()
            list(APPEND EER_UNARY_FLAGS "-DVULFORMER_INVOCATION_OPERANDS=1"
                "-DVULFORMER_FIXED_STORAGE_TABLE=1")
        endif()
        embed_dtype4_shader_family(
            "src/libvulformer/shaders/elementwise_unary_fp32.comp"
            "Unary${EER_UNARY_ADDRESS}" selected selected ${EER_UNARY_FLAGS})
        embed_dtype4_shader_family(
            "src/libvulformer/shaders/elementwise_unary_fp32.comp"
            "Unary${EER_UNARY_ADDRESS}_to_f32" selected float32 ${EER_UNARY_FLAGS})
        embed_dtype4_shader_family(
            "src/libvulformer/shaders/elementwise_unary_fp32.comp"
            "Unary${EER_UNARY_ADDRESS}_from_f32" float32 selected ${EER_UNARY_FLAGS})
    endforeach()
    embed_dtype4_shader_family(
        "src/libvulformer/shaders/elementwise_unary_fp32.comp"
        "UnaryInvocationWindows" selected selected
        "-DVULFORMER_INVOCATION_OPERANDS=1" "-DVULFORMER_INVOCATION_WINDOWS=1")
    embed_dtype4_shader_family(
        "src/libvulformer/shaders/elementwise_unary_fp32.comp"
        "UnaryInvocationWindows_to_f32" selected float32
        "-DVULFORMER_INVOCATION_OPERANDS=1" "-DVULFORMER_INVOCATION_WINDOWS=1")
    embed_dtype4_shader_family(
        "src/libvulformer/shaders/elementwise_unary_fp32.comp"
        "UnaryInvocationWindows_from_f32" float32 selected
        "-DVULFORMER_INVOCATION_OPERANDS=1" "-DVULFORMER_INVOCATION_WINDOWS=1")
    embed_dtype4_shader_family(
        "src/libvulformer/shaders/a4_2_gpt_oss_swiglu_fp32.comp"
        "ClippedSwiGlu" selected selected)
    embed_dtype4_shader_family(
        "src/libvulformer/shaders/grouped_gate_activation_fp32.comp"
        "GroupedGateActivationFixedDirect" selected selected
        "-DVULFORMER_FIXED_STORAGE_DIRECT=1"
        "-DVULFORMER_FIXED_STORAGE_PRIMARY=1")
    embed_dtype4_shader_family(
        "src/libvulformer/shaders/grouped_gate_activation_fp32.comp"
        "GroupedGateActivationFixed" selected selected
        "-DVULFORMER_INVOCATION_OPERANDS=1"
        "-DVULFORMER_FIXED_STORAGE_TABLE=1"
        "-DVULFORMER_FIXED_STORAGE_PRIMARY=1")
    embed_dtype4_shader_family(
        "src/libvulformer/shaders/row_sigmoid_multiply_fp32.comp"
        "RowSigmoidMultiply" selected selected)
    embed_dtype4_shader_family(
        "src/libvulformer/shaders/row_sigmoid_multiply_fp32.comp"
        "RowSigmoidMultiplyInvocation" selected selected
        "-DVULFORMER_INVOCATION_OPERANDS=1")
    embed_dtype4_shader_family(
        "src/libvulformer/shaders/row_sigmoid_multiply_fp32.comp"
        "RowSigmoidMultiplyInvocationWindows" selected selected
        "-DVULFORMER_INVOCATION_OPERANDS=1" "-DVULFORMER_INVOCATION_WINDOWS=1")
    embed_dtype4_shader_family(
        "src/libvulformer/shaders/row_sigmoid_multiply_fp32.comp"
        "RowSigmoidMultiplyFixed" selected selected
        "-DVULFORMER_INVOCATION_OPERANDS=1"
        "-DVULFORMER_FIXED_STORAGE_TABLE=1"
        "-DVULFORMER_FIXED_STORAGE_PRIMARY=1")
    embed_dtype4_shader_family(
        "src/libvulformer/shaders/row_sigmoid_multiply_fp32.comp"
        "RowSigmoidMultiplyFixedDirect" selected selected
        "-DVULFORMER_FIXED_STORAGE_TABLE=1"
        "-DVULFORMER_FIXED_STORAGE_PRIMARY=1"
        "-DVULFORMER_FIXED_STORAGE_DIRECT=1")
    embed_dtype4_shader_family(
        "src/libvulformer/shaders/split_half_rope_fp32.comp"
        "SplitHalfRopeFixed" selected selected
        "-DVULFORMER_FIXED_STORAGE_PRIMARY=1")
    embed_dtype4_shader_family(
        "src/libvulformer/shaders/interleaved_rope_fp32.comp"
        "InterleavedRopeFixed" selected selected
        "-DVULFORMER_FIXED_STORAGE_PRIMARY=1")
    embed_dtype4_shader_family(
        "src/libvulformer/shaders/compiled_split_half_rope_fp32.comp"
        "CompiledSplitHalfRopeFixed" selected selected
        "-DVULFORMER_FIXED_STORAGE_PRIMARY=1")
    embed_dtype4_shader_family(
        "src/libvulformer/shaders/compiled_interleaved_rope_fp32.comp"
        "CompiledInterleavedRopeFixed" selected selected
        "-DVULFORMER_FIXED_STORAGE_PRIMARY=1")
    embed_dtype4_shader_family(
        "src/libvulformer/shaders/routed_moe_fp32.comp"
        "RoutedMoeFixed" selected selected
        -DVULFORMER_FIXED_STORAGE_PRIMARY=1)
    foreach(DMC_FIXED_ACTIVATION IN ITEMS
            "row_sigmoid_multiply_fp32.comp;RowSigmoidMultiply;rowsigmoidmultiply")
        list(GET DMC_FIXED_ACTIVATION 0 DMC_FIXED_ACTIVATION_SOURCE)
        list(GET DMC_FIXED_ACTIVATION 1 DMC_FIXED_ACTIVATION_SYMBOL)
        list(GET DMC_FIXED_ACTIVATION 2 DMC_FIXED_ACTIVATION_FILE)
        embed_shader_variant(
            "src/libvulformer/shaders/${DMC_FIXED_ACTIVATION_SOURCE}"
            "k${DMC_FIXED_ACTIVATION_SYMBOL}FixedFp32Spv"
            "${VULKAN_SHADER_GEN_DIR}/${DMC_FIXED_ACTIVATION_FILE}_fixed_fp32.spv.hpp"
            "-DVULFORMER_INVOCATION_OPERANDS=1"
            "-DVULFORMER_FIXED_STORAGE_TABLE=1"
            "-DVULFORMER_FIXED_STORAGE_PRIMARY=1")
        embed_shader_variant(
            "src/libvulformer/shaders/${DMC_FIXED_ACTIVATION_SOURCE}"
            "k${DMC_FIXED_ACTIVATION_SYMBOL}FixedCorrectnessFp32Spv"
            "${VULKAN_SHADER_GEN_DIR}/${DMC_FIXED_ACTIVATION_FILE}_fixed_correctness_fp32.spv.hpp"
            "-DVULFORMER_INVOCATION_OPERANDS=1"
            "-DVULFORMER_FIXED_STORAGE_TABLE=1"
            "-DVULFORMER_FIXED_STORAGE_PRIMARY=1"
            "-DVULFORMER_COMPUTATION_MODE=1")
    endforeach()
    embed_dtype4_shader_family(
        "src/libvulformer/shaders/a4_2_route_select_fp32.comp"
        "RouteSelectFixedDirect" selected float32
        "-DVULFORMER_FIXED_STORAGE_PRIMARY=1")
    embed_dtype4_shader_family(
        "src/libvulformer/shaders/a4_2_route_select_fp32.comp"
        "RouteSelectFixedBank" selected float32
        "-DVULFORMER_FIXED_STORAGE_PRIMARY=1"
        "-DVULFORMER_FIXED_ROUTE_BANK=1")
    embed_dtype4_shader_family(
        "src/libvulformer/shaders/expert_route_compact_fp32.comp"
        "ExpertRouteCompact" selected selected)
    embed_dtype4_shader_family(
        "src/libvulformer/shaders/expert_route_scatter_fp32.comp"
        "ExpertRouteScatter" selected selected)
    embed_dtype4_shader_family(
        "src/libvulformer/shaders/a4_2_expert_merge_fp32.comp"
        "ExpertMergeFixedDirect" selected float32
        "-DVULFORMER_FIXED_STORAGE_PRIMARY=1")
    embed_dtype4_shader_family(
        "src/libvulformer/shaders/a4_2_expert_merge_fp32.comp"
        "ExpertMergeFixedBank" selected float32
        "-DVULFORMER_FIXED_STORAGE_PRIMARY=1"
        "-DVULFORMER_FIXED_MERGE_BANK=1")
    foreach(DTYPE4_GEMM IN ITEMS
            gemm_fp32_no_bias gemm_fp32_bias
            gemm_bf16_weight_no_bias gemm_bf16_weight_bias)
        string(REPLACE "gemm_" "Gemm_" DTYPE4_GEMM_STEM "${DTYPE4_GEMM}")
        foreach(GEMM_ADDRESS_MODE IN ITEMS Bank Direct)
            set(GEMM_ADDRESS_FLAGS "-DVULFORMER_FIXED_STORAGE_PRIMARY=1")
            if(GEMM_ADDRESS_MODE STREQUAL "Direct")
                list(APPEND GEMM_ADDRESS_FLAGS "-DVULFORMER_FIXED_STORAGE_DIRECT=1")
            endif()
            embed_dtype4_shader_family(
                "src/libvulformer/shaders/${DTYPE4_GEMM}.comp"
                "${DTYPE4_GEMM_STEM}_${GEMM_ADDRESS_MODE}_uniform" selected selected
                ${GEMM_ADDRESS_FLAGS})
            embed_dtype4_shader_family(
                "src/libvulformer/shaders/${DTYPE4_GEMM}.comp"
                "${DTYPE4_GEMM_STEM}_${GEMM_ADDRESS_MODE}_to_f32" selected float32
                ${GEMM_ADDRESS_FLAGS})
            embed_dtype4_shader_family(
                "src/libvulformer/shaders/${DTYPE4_GEMM}.comp"
                "${DTYPE4_GEMM_STEM}_${GEMM_ADDRESS_MODE}_from_f32" float32 selected
                ${GEMM_ADDRESS_FLAGS})
        endforeach()
    endforeach()
    embed_shader_variant(
        "src/libvulformer/shaders/gemm_bf16_weight_no_bias.comp"
        "kBf16WideRowsGemmSpv"
        "${VULKAN_SHADER_GEN_DIR}/bf16_wide_rows_gemm.spv.hpp"
        "-DVULFORMER_FIXED_STORAGE_PRIMARY=1"
        "-DVULFORMER_BF16_WIDE_ROWS=1")
    foreach(DTYPE4_EMBEDDING IN ITEMS
            token_embedding_gather_fp32
            token_embedding_gather_bf16
            f16_embedding_gather q4_0_embedding_gather
            q5_0_embedding_gather q5_1_embedding_gather
            q8_0_embedding_gather q4_k_embedding_gather
            q3_k_embedding_gather q5_k_embedding_gather q6_k_embedding_gather
            iq4_nl_embedding_gather iq4_xs_embedding_gather)
        string(REPLACE "_" "" DTYPE4_EMBEDDING_STEM "${DTYPE4_EMBEDDING}")
        embed_dtype4_shader_family(
            "src/libvulformer/shaders/${DTYPE4_EMBEDDING}.comp"
            "${DTYPE4_EMBEDDING_STEM}" float32 selected)
        embed_dtype4_shader_family(
            "src/libvulformer/shaders/${DTYPE4_EMBEDDING}.comp"
            "${DTYPE4_EMBEDDING_STEM}Invocation" float32 selected
            "-DVULFORMER_INVOCATION_OPERANDS=1")
    endforeach()
    foreach(DMC_SCALAR_EMBEDDING IN ITEMS fp32 bf16)
        if(DMC_SCALAR_EMBEDDING STREQUAL "fp32")
            set(DMC_SCALAR_EMBEDDING_SYMBOL "Fp32")
        else()
            set(DMC_SCALAR_EMBEDDING_SYMBOL "Bf16")
        endif()
        foreach(DMC_EMBEDDING_ADDRESS IN ITEMS Bank Direct)
            if(DMC_EMBEDDING_ADDRESS STREQUAL "Direct")
                set(DMC_EMBEDDING_DIRECT_DEFINE
                    "-DVULFORMER_FIXED_STORAGE_DIRECT=1")
            else()
                set(DMC_EMBEDDING_DIRECT_DEFINE "")
            endif()
            string(TOLOWER "${DMC_EMBEDDING_ADDRESS}" DMC_EMBEDDING_ADDRESS_STEM)
            embed_shader_variant(
                "src/libvulformer/shaders/token_embedding_gather_${DMC_SCALAR_EMBEDDING}.comp"
                "kTokenEmbedding${DMC_SCALAR_EMBEDDING_SYMBOL}Fixed${DMC_EMBEDDING_ADDRESS}Fp32Spv"
                "${VULKAN_SHADER_GEN_DIR}/token_embedding_${DMC_SCALAR_EMBEDDING}_fixed_${DMC_EMBEDDING_ADDRESS_STEM}_fp32.spv.hpp"
                "-DVULFORMER_FIXED_STORAGE_PRIMARY=1"
                ${DMC_EMBEDDING_DIRECT_DEFINE})
            embed_shader_variant(
                "src/libvulformer/shaders/token_embedding_gather_${DMC_SCALAR_EMBEDDING}.comp"
                "kTokenEmbedding${DMC_SCALAR_EMBEDDING_SYMBOL}Fixed${DMC_EMBEDDING_ADDRESS}CorrectnessFp32Spv"
                "${VULKAN_SHADER_GEN_DIR}/token_embedding_${DMC_SCALAR_EMBEDDING}_fixed_${DMC_EMBEDDING_ADDRESS_STEM}_correctness_fp32.spv.hpp"
                "-DVULFORMER_FIXED_STORAGE_PRIMARY=1"
                ${DMC_EMBEDDING_DIRECT_DEFINE}
                "-DVULFORMER_COMPUTATION_MODE=1")
            foreach(DMC_EMBEDDING_OUTPUT IN ITEMS F16 Bf16)
                if(DMC_EMBEDDING_OUTPUT STREQUAL "F16")
                    set(DMC_EMBEDDING_OUTPUT_STORAGE 1)
                    set(DMC_EMBEDDING_OUTPUT_STEM "f16")
                else()
                    set(DMC_EMBEDDING_OUTPUT_STORAGE 2)
                    set(DMC_EMBEDDING_OUTPUT_STEM "bf16")
                endif()
                embed_shader_variant(
                    "src/libvulformer/shaders/token_embedding_gather_${DMC_SCALAR_EMBEDDING}.comp"
                    "kTokenEmbedding${DMC_SCALAR_EMBEDDING_SYMBOL}Fixed${DMC_EMBEDDING_ADDRESS}${DMC_EMBEDDING_OUTPUT}Spv"
                    "${VULKAN_SHADER_GEN_DIR}/token_embedding_${DMC_SCALAR_EMBEDDING}_fixed_${DMC_EMBEDDING_ADDRESS_STEM}_${DMC_EMBEDDING_OUTPUT_STEM}.spv.hpp"
                    "-DVULFORMER_FIXED_STORAGE_PRIMARY=1"
                    ${DMC_EMBEDDING_DIRECT_DEFINE}
                    "-DVULFORMER_OUTPUT_STORAGE=${DMC_EMBEDDING_OUTPUT_STORAGE}")
            endforeach()
        endforeach()
    endforeach()
    set(DMC_PACKED_EMBEDDING_INVENTORY
        "#pragma once\n#include <array>\n#include <cstdint>\n#include <span>\n")
    foreach(DMC_PACKED_KIND IN ITEMS
            f16 q4_0 q5_0 q5_1 q8_0 q3_k q4_k q5_k q6_k iq4_nl iq4_xs palette)
        string(TOUPPER "${DMC_PACKED_KIND}" DMC_PACKED_SYMBOL)
        if(DMC_PACKED_KIND STREQUAL "palette")
            set(DMC_PACKED_SOURCE
                "src/libvulformer/shaders/four_bit_palette_embedding_gather.comp")
        else()
            set(DMC_PACKED_SOURCE
                "src/libvulformer/shaders/${DMC_PACKED_KIND}_embedding_gather.comp")
        endif()
        set(DMC_PACKED_SPANS "")
        set(DMC_PACKED_F16_SPANS "")
        set(DMC_PACKED_BF16_SPANS "")
        foreach(DMC_PACKED_ADDRESS IN ITEMS bank direct)
            if(DMC_PACKED_ADDRESS STREQUAL "direct")
                set(DMC_PACKED_DIRECT_DEFINE "-DVULFORMER_FIXED_STORAGE_DIRECT=1")
            else()
                set(DMC_PACKED_DIRECT_DEFINE "")
            endif()
            foreach(DMC_PACKED_MODE RANGE 0 1)
                set(DMC_PACKED_VAR
                    "kDmcPackedEmbedding${DMC_PACKED_SYMBOL}${DMC_PACKED_ADDRESS}C${DMC_PACKED_MODE}Spv")
                set(DMC_PACKED_HEADER
                    "${VULKAN_SHADER_GEN_DIR}/dmc_packed_embedding_${DMC_PACKED_KIND}_${DMC_PACKED_ADDRESS}_c${DMC_PACKED_MODE}.spv.hpp")
                embed_shader_variant(
                    "${DMC_PACKED_SOURCE}" "${DMC_PACKED_VAR}"
                    "${DMC_PACKED_HEADER}"
                    "-DVULFORMER_FIXED_STORAGE_PRIMARY=1"
                    ${DMC_PACKED_DIRECT_DEFINE}
                    "-DVULFORMER_INPUT_STORAGE=0"
                    "-DVULFORMER_OUTPUT_STORAGE=0"
                    "-DVULFORMER_COMPUTATION_MODE=${DMC_PACKED_MODE}")
                list(APPEND DTYPE4_VULKAN_GEN_HEADERS "${DMC_PACKED_HEADER}")
                string(APPEND DMC_PACKED_EMBEDDING_INVENTORY
                    "#include \"shaders/dmc_packed_embedding_${DMC_PACKED_KIND}_${DMC_PACKED_ADDRESS}_c${DMC_PACKED_MODE}.spv.hpp\"\n")
                string(APPEND DMC_PACKED_SPANS
                    "    std::span<const std::uint32_t>(${DMC_PACKED_VAR}),\n")
            endforeach()
            foreach(DMC_PACKED_OUTPUT IN ITEMS f16 bf16)
                if(DMC_PACKED_OUTPUT STREQUAL "f16")
                    set(DMC_PACKED_OUTPUT_STORAGE 1)
                else()
                    set(DMC_PACKED_OUTPUT_STORAGE 2)
                endif()
                set(DMC_PACKED_VAR
                    "kDmcPackedEmbedding${DMC_PACKED_SYMBOL}${DMC_PACKED_ADDRESS}${DMC_PACKED_OUTPUT}Spv")
                set(DMC_PACKED_HEADER
                    "${VULKAN_SHADER_GEN_DIR}/dmc_packed_embedding_${DMC_PACKED_KIND}_${DMC_PACKED_ADDRESS}_${DMC_PACKED_OUTPUT}.spv.hpp")
                embed_shader_variant(
                    "${DMC_PACKED_SOURCE}" "${DMC_PACKED_VAR}"
                    "${DMC_PACKED_HEADER}"
                    "-DVULFORMER_FIXED_STORAGE_PRIMARY=1"
                    ${DMC_PACKED_DIRECT_DEFINE}
                    "-DVULFORMER_INPUT_STORAGE=0"
                    "-DVULFORMER_OUTPUT_STORAGE=${DMC_PACKED_OUTPUT_STORAGE}")
                list(APPEND DTYPE4_VULKAN_GEN_HEADERS "${DMC_PACKED_HEADER}")
                string(APPEND DMC_PACKED_EMBEDDING_INVENTORY
                    "#include \"shaders/dmc_packed_embedding_${DMC_PACKED_KIND}_${DMC_PACKED_ADDRESS}_${DMC_PACKED_OUTPUT}.spv.hpp\"\n")
                if(DMC_PACKED_OUTPUT STREQUAL "f16")
                    string(APPEND DMC_PACKED_F16_SPANS
                        "    std::span<const std::uint32_t>(${DMC_PACKED_VAR}),\n    std::span<const std::uint32_t>(${DMC_PACKED_VAR}),\n")
                else()
                    string(APPEND DMC_PACKED_BF16_SPANS
                        "    std::span<const std::uint32_t>(${DMC_PACKED_VAR}),\n    std::span<const std::uint32_t>(${DMC_PACKED_VAR}),\n")
                endif()
            endforeach()
        endforeach()
        string(APPEND DMC_PACKED_EMBEDDING_INVENTORY
            "inline const std::array<std::span<const std::uint32_t>, 4> kDmcPackedEmbedding${DMC_PACKED_SYMBOL}{{\n${DMC_PACKED_SPANS}}};\n")
        string(APPEND DMC_PACKED_EMBEDDING_INVENTORY
            "inline const std::array<std::span<const std::uint32_t>, 4> kDmcPackedEmbedding${DMC_PACKED_SYMBOL}F16{{\n${DMC_PACKED_F16_SPANS}}};\n")
        string(APPEND DMC_PACKED_EMBEDDING_INVENTORY
            "inline const std::array<std::span<const std::uint32_t>, 4> kDmcPackedEmbedding${DMC_PACKED_SYMBOL}Bf16{{\n${DMC_PACKED_BF16_SPANS}}};\n")
    endforeach()
    set(DMC_PACKED_EMBEDDING_INVENTORY_HEADER
        "${VULKAN_SHADER_GEN_DIR}/dmc_packed_embedding_inventory.spv.hpp")
    file(GENERATE OUTPUT "${DMC_PACKED_EMBEDDING_INVENTORY_HEADER}"
        CONTENT "${DMC_PACKED_EMBEDDING_INVENTORY}")
    list(APPEND DTYPE4_VULKAN_GEN_HEADERS
        "${DMC_PACKED_EMBEDDING_INVENTORY_HEADER}")
    set(DTYPE4_SHADER_INVENTORY_HEADER
        "${VULKAN_SHADER_GEN_DIR}/dtype4_activation_inventory.spv.hpp")
    file(GENERATE OUTPUT "${DTYPE4_SHADER_INVENTORY_HEADER}"
        CONTENT "${DTYPE4_SHADER_INVENTORY}")
    list(APPEND DTYPE4_VULKAN_GEN_HEADERS
        "${DTYPE4_SHADER_INVENTORY_HEADER}")

    function(embed_gemm_row_variant SOURCE_FILE VAR_NAME HEADER_FILE ROWS)
        gemm_compiled_row_capacity(${ROWS} COMPILED_ROWS)
        if(ROWS EQUAL COMPILED_ROWS)
            # M1/M2 have no smaller row count sharing their module. Preserve
            # their existing constant-trip loops, especially decode M1.
            set(ROW_DEFINES "-DACTIVE_M=${COMPILED_ROWS}")
            if(COMPILED_ROWS GREATER 2)
                list(APPEND ROW_DEFINES "-DVULFORMER_DYNAMIC_M=1")
            endif()
            embed_shader_variant("${SOURCE_FILE}" "${VAR_NAME}" "${HEADER_FILE}"
                ${ARGN} ${ROW_DEFINES})
        else()
            # Both spelling conventions belong to the existing inventory.
            string(REGEX REPLACE "M${ROWS}(Spv|F32CorrectnessSpv)$"
                "M${COMPILED_ROWS}\\1" TARGET_VAR "${VAR_NAME}")
            string(REGEX REPLACE "_m${ROWS}([_F])" "_m${COMPILED_ROWS}\\1"
                TARGET_VAR "${TARGET_VAR}")
            string(REGEX REPLACE "_m${ROWS}([_.])" "_m${COMPILED_ROWS}\\1"
                TARGET_HEADER "${HEADER_FILE}")
            alias_shader_variant("${VAR_NAME}" "${HEADER_FILE}"
                "${TARGET_VAR}" "${TARGET_HEADER}")
        endif()
    endfunction()

    set(Q42_SHADER_INVENTORY "#pragma once\n#include <array>\n#include <cstdint>\n#include <span>\n")
    foreach(Q42_FORMAT IN ITEMS f16 q4_0 q5_0 q5_1 q8_0 q3_k q4_k q5_k q6_k mxfp4 iq4_nl iq4_xs)
        string(TOUPPER "${Q42_FORMAT}" Q42_FORMAT_UPPER)
        set(Q42_FORMAT_SPANS "")
        foreach(Q42_ROWS RANGE 1 32)
            embed_gemm_row_variant(
                "src/libvulformer/shaders/${Q42_FORMAT}_gemm.comp"
                "k${Q42_FORMAT_UPPER}GemmM${Q42_ROWS}Spv"
                "${VULKAN_SHADER_GEN_DIR}/${Q42_FORMAT}_gemm_m${Q42_ROWS}.spv.hpp"
                ${Q42_ROWS}
            )
            list(APPEND Q42_VULKAN_GEN_HEADERS
                "${VULKAN_SHADER_GEN_DIR}/${Q42_FORMAT}_gemm_m${Q42_ROWS}.spv.hpp")
            string(APPEND Q42_SHADER_INVENTORY
                "#include \"shaders/${Q42_FORMAT}_gemm_m${Q42_ROWS}.spv.hpp\"\n")
            string(APPEND Q42_FORMAT_SPANS
                "    std::span<const std::uint32_t>(k${Q42_FORMAT_UPPER}GemmM${Q42_ROWS}Spv),\n")
        endforeach()
        string(APPEND Q42_SHADER_INVENTORY
            "inline const std::array<std::span<const std::uint32_t>, 32> k${Q42_FORMAT_UPPER}GemmByM{{\n${Q42_FORMAT_SPANS}}};\n")
    endforeach()
    set(Q42_Q5_0_M1_HEADER
        "${VULKAN_SHADER_GEN_DIR}/q5_0_output_parallel_m1.spv.hpp")
    embed_shader_variant(
        "src/libvulformer/shaders/q5_0_output_parallel_m1.comp"
        "kQ5_0OutputParallelM1Spv"
        "${Q42_Q5_0_M1_HEADER}"
        "-DQ5_0_M1_LOCAL_SIZE_X=64")
    list(APPEND Q42_VULKAN_GEN_HEADERS "${Q42_Q5_0_M1_HEADER}")
    string(APPEND Q42_SHADER_INVENTORY
        "#include \"shaders/q5_0_output_parallel_m1.spv.hpp\"\n")
    set(Q42_Q5_0_SELECTED_OUTPUT_TILE 4)
    set(Q42_Q5_0_SELECTED_LOCAL_SIZE_X 64)
    set(Q42_Q5_0_ROW_TILED_SPANS "")
    foreach(Q42_ROWS RANGE 2 32)
        set(Q42_Q5_0_ROW_TILED_HEADER
            "${VULKAN_SHADER_GEN_DIR}/q5_0_output_row_tiled_m${Q42_ROWS}.spv.hpp")
        embed_gemm_row_variant(
            "src/libvulformer/shaders/q5_0_output_row_tiled.comp"
            "kQ5_0OutputRowTiledM${Q42_ROWS}Spv"
            "${Q42_Q5_0_ROW_TILED_HEADER}"
            ${Q42_ROWS}
            "-DQ5_0_OUTPUT_TILE=${Q42_Q5_0_SELECTED_OUTPUT_TILE}"
            "-DQ5_0_LOCAL_SIZE_X=${Q42_Q5_0_SELECTED_LOCAL_SIZE_X}")
        list(APPEND Q42_VULKAN_GEN_HEADERS "${Q42_Q5_0_ROW_TILED_HEADER}")
        string(APPEND Q42_SHADER_INVENTORY
            "#include \"shaders/q5_0_output_row_tiled_m${Q42_ROWS}.spv.hpp\"\n")
        string(APPEND Q42_Q5_0_ROW_TILED_SPANS
            "    std::span<const std::uint32_t>(kQ5_0OutputRowTiledM${Q42_ROWS}Spv),\n")
    endforeach()
    string(APPEND Q42_SHADER_INVENTORY
        "inline const std::array<std::span<const std::uint32_t>, 31> kQ5_0RowTiledM2To32Spv{{\n${Q42_Q5_0_ROW_TILED_SPANS}}};\n")
    foreach(Q42_SCALAR_ROWS IN ITEMS 6 8)
        set(Q42_Q5_0_SCALAR_HEADER
            "${VULKAN_SHADER_GEN_DIR}/q5_0_scalar_row_tiled_m${Q42_SCALAR_ROWS}_local32.spv.hpp")
        embed_shader_variant(
            "src/libvulformer/shaders/q5_0_scalar_row_tiled.comp"
            "kQ5_0ScalarRowTiledM${Q42_SCALAR_ROWS}Local32Spv"
            "${Q42_Q5_0_SCALAR_HEADER}"
            "-DACTIVE_M=${Q42_SCALAR_ROWS}"
            "-DQ5_0_LOCAL_SIZE_X=32")
        list(APPEND Q42_VULKAN_GEN_HEADERS "${Q42_Q5_0_SCALAR_HEADER}")
        string(APPEND Q42_SHADER_INVENTORY
            "#include \"shaders/q5_0_scalar_row_tiled_m${Q42_SCALAR_ROWS}_local32.spv.hpp\"\n")
    endforeach()
    set(Q42_Q5_0_SCALAR_M8_LOCAL64_HEADER
        "${VULKAN_SHADER_GEN_DIR}/q5_0_scalar_row_tiled_m8_local64.spv.hpp")
    embed_shader_variant(
        "src/libvulformer/shaders/q5_0_scalar_row_tiled.comp"
        "kQ5_0ScalarRowTiledM8Local64Spv"
        "${Q42_Q5_0_SCALAR_M8_LOCAL64_HEADER}"
        "-DACTIVE_M=8" "-DQ5_0_LOCAL_SIZE_X=64")
    list(APPEND Q42_VULKAN_GEN_HEADERS
        "${Q42_Q5_0_SCALAR_M8_LOCAL64_HEADER}")
    string(APPEND Q42_SHADER_INVENTORY
        "#include \"shaders/q5_0_scalar_row_tiled_m8_local64.spv.hpp\"\n")
    set(Q42_SHADER_INVENTORY_HEADER
        "${VULKAN_SHADER_GEN_DIR}/quantized_gemm_inventory.spv.hpp")
    file(GENERATE OUTPUT "${Q42_SHADER_INVENTORY_HEADER}"
        CONTENT "${Q42_SHADER_INVENTORY}")
    list(APPEND Q42_VULKAN_GEN_HEADERS "${Q42_SHADER_INVENTORY_HEADER}")

    # DTYPE4B retains the tuned Q5_0 algorithm identities while compiling
    # two-byte activation storage, including uint16-backed BFloat16, and the
    # two Float32 bridge directions.
    set(DTYPE4B_Q5_0_SHADER_INVENTORY
        "#pragma once\n#include <array>\n#include <cstdint>\n#include <span>\n")
    foreach(DTYPE4B_Q5_0_FAMILY IN ITEMS m1 scalar_m6 scalar_m8 scalar_m8_l64)
        if(DTYPE4B_Q5_0_FAMILY STREQUAL "m1")
            set(DTYPE4B_Q5_0_SOURCE
                "src/libvulformer/shaders/q5_0_output_parallel_m1.comp")
            set(DTYPE4B_Q5_0_FAMILY_DEFINES "-DQ5_0_M1_LOCAL_SIZE_X=64")
        elseif(DTYPE4B_Q5_0_FAMILY STREQUAL "scalar_m6")
            set(DTYPE4B_Q5_0_SOURCE
                "src/libvulformer/shaders/q5_0_scalar_row_tiled.comp")
            set(DTYPE4B_Q5_0_FAMILY_DEFINES
                "-DACTIVE_M=6;-DQ5_0_LOCAL_SIZE_X=32")
        elseif(DTYPE4B_Q5_0_FAMILY STREQUAL "scalar_m8")
            set(DTYPE4B_Q5_0_SOURCE
                "src/libvulformer/shaders/q5_0_scalar_row_tiled.comp")
            set(DTYPE4B_Q5_0_FAMILY_DEFINES
                "-DACTIVE_M=8;-DQ5_0_LOCAL_SIZE_X=32")
        else()
            set(DTYPE4B_Q5_0_SOURCE
                "src/libvulformer/shaders/q5_0_scalar_row_tiled.comp")
            set(DTYPE4B_Q5_0_FAMILY_DEFINES
                "-DACTIVE_M=8;-DQ5_0_LOCAL_SIZE_X=64")
        endif()
        foreach(DTYPE4B_Q5_0_DIRECTION IN ITEMS uniform to_f32 from_f32)
            set(DTYPE4B_Q5_0_SPANS "")
            foreach(DTYPE4B_Q5_0_COMPUTATION RANGE 0 1)
                foreach(DTYPE4B_Q5_0_STORAGE IN ITEMS 1 2 3)
                    if(DTYPE4B_Q5_0_DIRECTION STREQUAL "uniform")
                        set(DTYPE4B_Q5_0_INPUT ${DTYPE4B_Q5_0_STORAGE})
                        set(DTYPE4B_Q5_0_OUTPUT ${DTYPE4B_Q5_0_STORAGE})
                    elseif(DTYPE4B_Q5_0_DIRECTION STREQUAL "to_f32")
                        set(DTYPE4B_Q5_0_INPUT ${DTYPE4B_Q5_0_STORAGE})
                        set(DTYPE4B_Q5_0_OUTPUT 0)
                    else()
                        set(DTYPE4B_Q5_0_INPUT 0)
                        set(DTYPE4B_Q5_0_OUTPUT ${DTYPE4B_Q5_0_STORAGE})
                    endif()
                    set(DTYPE4B_Q5_0_STEM
                        "dtype4b_q5_0_${DTYPE4B_Q5_0_FAMILY}_${DTYPE4B_Q5_0_DIRECTION}_c${DTYPE4B_Q5_0_COMPUTATION}_s${DTYPE4B_Q5_0_STORAGE}")
                    set(DTYPE4B_Q5_0_VAR
                        "kDtype4bQ5_0_${DTYPE4B_Q5_0_FAMILY}_${DTYPE4B_Q5_0_DIRECTION}_c${DTYPE4B_Q5_0_COMPUTATION}_s${DTYPE4B_Q5_0_STORAGE}Spv")
                    set(DTYPE4B_Q5_0_HEADER
                        "${VULKAN_SHADER_GEN_DIR}/${DTYPE4B_Q5_0_STEM}.spv.hpp")
                    embed_shader_variant(
                        "${DTYPE4B_Q5_0_SOURCE}"
                        "${DTYPE4B_Q5_0_VAR}"
                        "${DTYPE4B_Q5_0_HEADER}"
                        ${DTYPE4B_Q5_0_FAMILY_DEFINES}
                        "-DVULFORMER_INPUT_STORAGE=${DTYPE4B_Q5_0_INPUT}"
                        "-DVULFORMER_OUTPUT_STORAGE=${DTYPE4B_Q5_0_OUTPUT}"
                        "-DVULFORMER_COMPUTATION_MODE=${DTYPE4B_Q5_0_COMPUTATION}")
                    list(APPEND Q42_VULKAN_GEN_HEADERS
                        "${DTYPE4B_Q5_0_HEADER}")
                    string(APPEND DTYPE4B_Q5_0_SHADER_INVENTORY
                        "#include \"shaders/${DTYPE4B_Q5_0_STEM}.spv.hpp\"\n")
                    string(APPEND DTYPE4B_Q5_0_SPANS
                        "    std::span<const std::uint32_t>(${DTYPE4B_Q5_0_VAR}),\n")
                endforeach()
            endforeach()
            string(APPEND DTYPE4B_Q5_0_SHADER_INVENTORY
                "inline const std::array<std::span<const std::uint32_t>, 6> kDtype4bQ5_0_${DTYPE4B_Q5_0_FAMILY}_${DTYPE4B_Q5_0_DIRECTION}{{\n${DTYPE4B_Q5_0_SPANS}}};\n")
        endforeach()
    endforeach()
    # Preserve exact-row selectors while sharing their upper-power-of-two
    # compiled storage/computation modules.
    foreach(DTYPE4B_Q5_0_DIRECTION IN ITEMS uniform to_f32 from_f32)
        set(DTYPE4B_Q5_0_ROW_ARRAY_MEMBERS "")
        foreach(DTYPE4B_Q5_0_ROWS RANGE 2 32)
            set(DTYPE4B_Q5_0_ROW_SPANS "")
            foreach(DTYPE4B_Q5_0_COMPUTATION RANGE 0 1)
                foreach(DTYPE4B_Q5_0_STORAGE IN ITEMS 1 2 3)
                    if(DTYPE4B_Q5_0_DIRECTION STREQUAL "uniform")
                        set(DTYPE4B_Q5_0_INPUT ${DTYPE4B_Q5_0_STORAGE})
                        set(DTYPE4B_Q5_0_OUTPUT ${DTYPE4B_Q5_0_STORAGE})
                    elseif(DTYPE4B_Q5_0_DIRECTION STREQUAL "to_f32")
                        set(DTYPE4B_Q5_0_INPUT ${DTYPE4B_Q5_0_STORAGE})
                        set(DTYPE4B_Q5_0_OUTPUT 0)
                    else()
                        set(DTYPE4B_Q5_0_INPUT 0)
                        set(DTYPE4B_Q5_0_OUTPUT ${DTYPE4B_Q5_0_STORAGE})
                    endif()
                    set(DTYPE4B_Q5_0_STEM
                        "dtype4b_q5_0_row_tiled_m${DTYPE4B_Q5_0_ROWS}_${DTYPE4B_Q5_0_DIRECTION}_c${DTYPE4B_Q5_0_COMPUTATION}_s${DTYPE4B_Q5_0_STORAGE}")
                    set(DTYPE4B_Q5_0_VAR
                        "kDtype4bQ5_0_row_tiled_m${DTYPE4B_Q5_0_ROWS}_${DTYPE4B_Q5_0_DIRECTION}_c${DTYPE4B_Q5_0_COMPUTATION}_s${DTYPE4B_Q5_0_STORAGE}Spv")
                    set(DTYPE4B_Q5_0_HEADER
                        "${VULKAN_SHADER_GEN_DIR}/${DTYPE4B_Q5_0_STEM}.spv.hpp")
                    embed_gemm_row_variant(
                        "src/libvulformer/shaders/q5_0_output_row_tiled.comp"
                        "${DTYPE4B_Q5_0_VAR}"
                        "${DTYPE4B_Q5_0_HEADER}"
                        ${DTYPE4B_Q5_0_ROWS}
                        "-DQ5_0_OUTPUT_TILE=4"
                        "-DQ5_0_LOCAL_SIZE_X=64"
                        "-DVULFORMER_INPUT_STORAGE=${DTYPE4B_Q5_0_INPUT}"
                        "-DVULFORMER_OUTPUT_STORAGE=${DTYPE4B_Q5_0_OUTPUT}"
                        "-DVULFORMER_COMPUTATION_MODE=${DTYPE4B_Q5_0_COMPUTATION}")
                    list(APPEND Q42_VULKAN_GEN_HEADERS
                        "${DTYPE4B_Q5_0_HEADER}")
                    string(APPEND DTYPE4B_Q5_0_SHADER_INVENTORY
                        "#include \"shaders/${DTYPE4B_Q5_0_STEM}.spv.hpp\"\n")
                    string(APPEND DTYPE4B_Q5_0_ROW_SPANS
                        "    std::span<const std::uint32_t>(${DTYPE4B_Q5_0_VAR}),\n")
                endforeach()
            endforeach()
            string(APPEND DTYPE4B_Q5_0_SHADER_INVENTORY
                "inline const std::array<std::span<const std::uint32_t>, 6> kDtype4bQ5_0_row_tiled_m${DTYPE4B_Q5_0_ROWS}_${DTYPE4B_Q5_0_DIRECTION}{{\n${DTYPE4B_Q5_0_ROW_SPANS}}};\n")
            string(APPEND DTYPE4B_Q5_0_ROW_ARRAY_MEMBERS
                "    kDtype4bQ5_0_row_tiled_m${DTYPE4B_Q5_0_ROWS}_${DTYPE4B_Q5_0_DIRECTION},\n")
        endforeach()
        string(APPEND DTYPE4B_Q5_0_SHADER_INVENTORY
            "inline const std::array<std::array<std::span<const std::uint32_t>, 6>, 31> kDtype4bQ5_0_row_tiled_${DTYPE4B_Q5_0_DIRECTION}{{\n${DTYPE4B_Q5_0_ROW_ARRAY_MEMBERS}}};\n")
    endforeach()
    # DTYPE5A gives Float32 Correctness the same frozen Q5_0 geometries as
    # Performance. These modules are separate from the generic Q5_0 fallback.
    foreach(DTYPE5_Q5_FAMILY IN ITEMS m1 scalar_m6 scalar_m8 scalar_m8_l64)
        if(DTYPE5_Q5_FAMILY STREQUAL "m1")
            set(DTYPE5_Q5_SOURCE
                "src/libvulformer/shaders/q5_0_output_parallel_m1.comp")
            set(DTYPE5_Q5_DEFINES "-DQ5_0_M1_LOCAL_SIZE_X=64")
        elseif(DTYPE5_Q5_FAMILY STREQUAL "scalar_m6")
            set(DTYPE5_Q5_SOURCE
                "src/libvulformer/shaders/q5_0_scalar_row_tiled.comp")
            set(DTYPE5_Q5_DEFINES
                "-DACTIVE_M=6;-DQ5_0_LOCAL_SIZE_X=32")
        elseif(DTYPE5_Q5_FAMILY STREQUAL "scalar_m8")
            set(DTYPE5_Q5_SOURCE
                "src/libvulformer/shaders/q5_0_scalar_row_tiled.comp")
            set(DTYPE5_Q5_DEFINES
                "-DACTIVE_M=8;-DQ5_0_LOCAL_SIZE_X=32")
        else()
            set(DTYPE5_Q5_SOURCE
                "src/libvulformer/shaders/q5_0_scalar_row_tiled.comp")
            set(DTYPE5_Q5_DEFINES
                "-DACTIVE_M=8;-DQ5_0_LOCAL_SIZE_X=64")
        endif()
        set(DTYPE5_Q5_STEM "dtype5_q5_0_${DTYPE5_Q5_FAMILY}_f32_correctness")
        set(DTYPE5_Q5_VAR "kDtype5Q5_0_${DTYPE5_Q5_FAMILY}F32CorrectnessSpv")
        set(DTYPE5_Q5_HEADER
            "${VULKAN_SHADER_GEN_DIR}/${DTYPE5_Q5_STEM}.spv.hpp")
        embed_shader_variant(
            "${DTYPE5_Q5_SOURCE}" "${DTYPE5_Q5_VAR}"
            "${DTYPE5_Q5_HEADER}" ${DTYPE5_Q5_DEFINES}
            "-DVULFORMER_INPUT_STORAGE=0"
            "-DVULFORMER_OUTPUT_STORAGE=0"
            "-DVULFORMER_COMPUTATION_MODE=1")
        list(APPEND Q42_VULKAN_GEN_HEADERS "${DTYPE5_Q5_HEADER}")
        string(APPEND DTYPE4B_Q5_0_SHADER_INVENTORY
            "#include \"shaders/${DTYPE5_Q5_STEM}.spv.hpp\"\n")
        string(APPEND DTYPE4B_Q5_0_SHADER_INVENTORY
            "inline const std::span<const std::uint32_t> kDtype5Q5_0_${DTYPE5_Q5_FAMILY}F32Correctness(${DTYPE5_Q5_VAR});\n")
    endforeach()
    set(DTYPE5_Q5_ROW_SPANS "")
    foreach(DTYPE5_Q5_ROWS RANGE 2 32)
        set(DTYPE5_Q5_STEM
            "dtype5_q5_0_row_tiled_m${DTYPE5_Q5_ROWS}_f32_correctness")
        set(DTYPE5_Q5_VAR
            "kDtype5Q5_0_row_tiled_m${DTYPE5_Q5_ROWS}F32CorrectnessSpv")
        set(DTYPE5_Q5_HEADER
            "${VULKAN_SHADER_GEN_DIR}/${DTYPE5_Q5_STEM}.spv.hpp")
        embed_gemm_row_variant(
            "src/libvulformer/shaders/q5_0_output_row_tiled.comp"
            "${DTYPE5_Q5_VAR}" "${DTYPE5_Q5_HEADER}"
            ${DTYPE5_Q5_ROWS}
            "-DQ5_0_OUTPUT_TILE=4" "-DQ5_0_LOCAL_SIZE_X=64"
            "-DVULFORMER_INPUT_STORAGE=0"
            "-DVULFORMER_OUTPUT_STORAGE=0"
            "-DVULFORMER_COMPUTATION_MODE=1")
        list(APPEND Q42_VULKAN_GEN_HEADERS "${DTYPE5_Q5_HEADER}")
        string(APPEND DTYPE4B_Q5_0_SHADER_INVENTORY
            "#include \"shaders/${DTYPE5_Q5_STEM}.spv.hpp\"\n")
        string(APPEND DTYPE5_Q5_ROW_SPANS
            "    std::span<const std::uint32_t>(${DTYPE5_Q5_VAR}),\n")
    endforeach()
    string(APPEND DTYPE4B_Q5_0_SHADER_INVENTORY
        "inline const std::array<std::span<const std::uint32_t>, 31> kDtype5Q5_0RowTiledF32Correctness{{\n${DTYPE5_Q5_ROW_SPANS}}};\n")
    set(DTYPE4B_Q5_0_SHADER_INVENTORY_HEADER
        "${VULKAN_SHADER_GEN_DIR}/dtype4b_q5_0_optimized_inventory.spv.hpp")
    file(GENERATE OUTPUT "${DTYPE4B_Q5_0_SHADER_INVENTORY_HEADER}"
        CONTENT "${DTYPE4B_Q5_0_SHADER_INVENTORY}")
    list(APPEND Q42_VULKAN_GEN_HEADERS
        "${DTYPE4B_Q5_0_SHADER_INVENTORY_HEADER}")

    # Q8ACT1 defines these modules; Q8ACT2 also binds them through the
    # ordinary Q5_0 Performance service candidate inventory.
    set(Q8ACT1_SHADER_INVENTORY
        "#pragma once\n#include <array>\n#include <cstdint>\n#include <span>\n")
    foreach(Q8ACT1_STORAGE RANGE 0 3)
        set(Q8ACT1_CONVERT_FIXED_HEADER
            "${VULKAN_SHADER_GEN_DIR}/q8act1_convert_fixed_s${Q8ACT1_STORAGE}.spv.hpp")
        embed_shader_variant(
            "src/libvulformer/shaders/packed_int8_input_convert.comp"
            "kQ8Act1ConvertFixedS${Q8ACT1_STORAGE}Spv"
            "${Q8ACT1_CONVERT_FIXED_HEADER}"
            "-DVULFORMER_INPUT_STORAGE=${Q8ACT1_STORAGE}"
            "-DVULFORMER_OUTPUT_STORAGE=0"
            "-DVULFORMER_INVOCATION_OPERANDS=1"
            "-DVULFORMER_FIXED_STORAGE_PRIMARY=1"
            "-DVULFORMER_CONVERSION_INPUT_PORT=2u"
            "-DVULFORMER_CONVERSION_OUTPUT_PORT=0u")
        list(APPEND Q42_VULKAN_GEN_HEADERS "${Q8ACT1_CONVERT_FIXED_HEADER}")
        string(APPEND Q8ACT1_SHADER_INVENTORY
            "#include \"shaders/q8act1_convert_fixed_s${Q8ACT1_STORAGE}.spv.hpp\"\n")
        string(APPEND Q8ACT1_CONVERT_FIXED_SPANS
            "    std::span<const std::uint32_t>(kQ8Act1ConvertFixedS${Q8ACT1_STORAGE}Spv),\n")
    endforeach()
    # The order is the contiguous typed int8 kernel/geometry inventory.
    set(Q8ACT1_GEMM_TILES
        "32,2,8" "64,2,8" "32,1,8" "64,1,8"
        "32,2,4" "64,2,4" "32,1,4" "64,1,4")
    set(Q8ACT1_GEMM_TILE_INDEX 0)
    foreach(Q8ACT1_TILE IN LISTS Q8ACT1_GEMM_TILES)
        string(REPLACE "," ";" Q8ACT1_TILE_FIELDS "${Q8ACT1_TILE}")
        list(GET Q8ACT1_TILE_FIELDS 0 Q8ACT1_LOCAL)
        list(GET Q8ACT1_TILE_FIELDS 1 Q8ACT1_COLUMNS)
        list(GET Q8ACT1_TILE_FIELDS 2 Q8ACT1_ROWS)
        string(APPEND Q8ACT1_GEMM_SPANS "    {\n")
        foreach(Q8ACT1_STORAGE RANGE 0 3)
            set(Q8ACT1_GEMM_SYMBOL
                "kQ8Act1Q5GemmT${Q8ACT1_GEMM_TILE_INDEX}S${Q8ACT1_STORAGE}Spv")
            set(Q8ACT1_GEMM_STEM
                "q8act1_q5_0_gemm_t${Q8ACT1_GEMM_TILE_INDEX}_s${Q8ACT1_STORAGE}")
            set(Q8ACT1_GEMM_HEADER
                "${VULKAN_SHADER_GEN_DIR}/${Q8ACT1_GEMM_STEM}.spv.hpp")
            embed_shader_variant(
                "src/libvulformer/shaders/packed_int8_input_gemm.comp"
                "${Q8ACT1_GEMM_SYMBOL}"
                "${Q8ACT1_GEMM_HEADER}"
                "-DVULFORMER_INPUT_STORAGE=0"
                "-DVULFORMER_OUTPUT_STORAGE=${Q8ACT1_STORAGE}"
                "-DQ8ACT_LOCAL_SIZE=${Q8ACT1_LOCAL}"
                "-DQ8ACT_COLUMN_TILE=${Q8ACT1_COLUMNS}"
                "-DQ8ACT_ROW_TILE=${Q8ACT1_ROWS}"
                "-DQ8ACT_WEIGHT_FORMAT=6")
            list(APPEND Q42_VULKAN_GEN_HEADERS "${Q8ACT1_GEMM_HEADER}")
            string(APPEND Q8ACT1_SHADER_INVENTORY
                "#include \"shaders/${Q8ACT1_GEMM_STEM}.spv.hpp\"\n")
            string(APPEND Q8ACT1_GEMM_SPANS
                "      std::span<const std::uint32_t>(${Q8ACT1_GEMM_SYMBOL}),\n")
        endforeach()
        string(APPEND Q8ACT1_GEMM_SPANS "    },\n")
        set(Q8ACT1_DIAGNOSTIC_GEMM_SYMBOL
            "kKvr1_1Q5GemmT${Q8ACT1_GEMM_TILE_INDEX}Spv")
        set(Q8ACT1_DIAGNOSTIC_GEMM_STEM
            "kvr1_1_q5_0_gemm_t${Q8ACT1_GEMM_TILE_INDEX}")
        set(Q8ACT1_DIAGNOSTIC_GEMM_HEADER
            "${VULKAN_SHADER_GEN_DIR}/${Q8ACT1_DIAGNOSTIC_GEMM_STEM}.spv.hpp")
        embed_shader_variant(
            "src/libvulformer/shaders/packed_int8_input_gemm.comp"
            "${Q8ACT1_DIAGNOSTIC_GEMM_SYMBOL}"
            "${Q8ACT1_DIAGNOSTIC_GEMM_HEADER}"
            "-DVULFORMER_INPUT_STORAGE=0"
            "-DVULFORMER_OUTPUT_STORAGE=0"
            "-DQ8ACT_LOCAL_SIZE=${Q8ACT1_LOCAL}"
            "-DQ8ACT_COLUMN_TILE=${Q8ACT1_COLUMNS}"
            "-DQ8ACT_ROW_TILE=${Q8ACT1_ROWS}"
            "-DQ8ACT_WEIGHT_FORMAT=6"
            "-DQ8ACT_CAPTURE_INTEGER_PARTIALS=1")
        list(APPEND Q42_VULKAN_GEN_HEADERS
            "${Q8ACT1_DIAGNOSTIC_GEMM_HEADER}")
        string(APPEND Q8ACT1_SHADER_INVENTORY
            "#include \"shaders/${Q8ACT1_DIAGNOSTIC_GEMM_STEM}.spv.hpp\"\n")
        string(APPEND Q8ACT1_DIAGNOSTIC_GEMM_SPANS
            "    std::span<const std::uint32_t>(${Q8ACT1_DIAGNOSTIC_GEMM_SYMBOL}),\n")
        math(EXPR Q8ACT1_GEMM_TILE_INDEX "${Q8ACT1_GEMM_TILE_INDEX} + 1")
    endforeach()
    string(APPEND Q8ACT1_SHADER_INVENTORY
        "inline const std::array<std::span<const std::uint32_t>, 4> kQ8Act1ConvertFixedModules{{\n${Q8ACT1_CONVERT_FIXED_SPANS}}};\n")
    string(APPEND Q8ACT1_SHADER_INVENTORY
        "inline const std::array<std::array<std::span<const std::uint32_t>, 4>, 8> kQ8Act1Q5GemmModules{{\n${Q8ACT1_GEMM_SPANS}}};\n")
    string(APPEND Q8ACT1_SHADER_INVENTORY
        "inline const std::array<std::span<const std::uint32_t>, 8> kKvr1_1Q5GemmModules{{\n${Q8ACT1_DIAGNOSTIC_GEMM_SPANS}}};\n")
    # KVR1.3 reuses the converted-input operation owner with a wider scratch
    # representation and one explicit diagnostic Q5_0 consumer.
    foreach(KVR1_3_STORAGE RANGE 0 3)
        set(KVR1_3_CONVERT_FIXED_HEADER
            "${VULKAN_SHADER_GEN_DIR}/packed_int16_input_convert_fixed_s${KVR1_3_STORAGE}.spv.hpp")
        embed_shader_variant(
            "src/libvulformer/shaders/packed_int16_input_convert.comp"
            "kKvr1_3ConvertFixedS${KVR1_3_STORAGE}Spv"
            "${KVR1_3_CONVERT_FIXED_HEADER}"
            "-DVULFORMER_INPUT_STORAGE=${KVR1_3_STORAGE}"
            "-DVULFORMER_OUTPUT_STORAGE=0"
            "-DVULFORMER_INVOCATION_OPERANDS=1"
            "-DVULFORMER_FIXED_STORAGE_PRIMARY=1"
            "-DVULFORMER_CONVERSION_INPUT_PORT=2u"
            "-DVULFORMER_CONVERSION_OUTPUT_PORT=0u")
        list(APPEND Q42_VULKAN_GEN_HEADERS "${KVR1_3_CONVERT_FIXED_HEADER}")
        string(APPEND Q8ACT1_SHADER_INVENTORY
            "#include \"shaders/packed_int16_input_convert_fixed_s${KVR1_3_STORAGE}.spv.hpp\"\n")
        string(APPEND KVR1_3_CONVERT_FIXED_SPANS
            "    std::span<const std::uint32_t>(kKvr1_3ConvertFixedS${KVR1_3_STORAGE}Spv),\n")

        # Standalone conversion owns only input/output ports 0/1. Projection
        # conversion shares its established three-port frame (2/0).
        set(KVR1_3_CONVERT_STANDALONE_FIXED_HEADER
            "${VULKAN_SHADER_GEN_DIR}/packed_int16_input_convert_standalone_fixed_s${KVR1_3_STORAGE}.spv.hpp")
        embed_shader_variant(
            "src/libvulformer/shaders/packed_int16_input_convert.comp"
            "kKvr1_3ConvertStandaloneFixedS${KVR1_3_STORAGE}Spv"
            "${KVR1_3_CONVERT_STANDALONE_FIXED_HEADER}"
            "-DVULFORMER_INPUT_STORAGE=${KVR1_3_STORAGE}"
            "-DVULFORMER_OUTPUT_STORAGE=0"
            "-DVULFORMER_INVOCATION_OPERANDS=1"
            "-DVULFORMER_FIXED_STORAGE_PRIMARY=1"
            "-DVULFORMER_BUFFER_DEVICE_ADDRESS=1"
            "-DVULFORMER_CONVERSION_INPUT_PORT=0u"
            "-DVULFORMER_CONVERSION_OUTPUT_PORT=1u")
        list(APPEND Q42_VULKAN_GEN_HEADERS "${KVR1_3_CONVERT_STANDALONE_FIXED_HEADER}")
        string(APPEND Q8ACT1_SHADER_INVENTORY
            "#include \"shaders/packed_int16_input_convert_standalone_fixed_s${KVR1_3_STORAGE}.spv.hpp\"\n")
        string(APPEND KVR1_3_CONVERT_STANDALONE_FIXED_SPANS
            "    std::span<const std::uint32_t>(kKvr1_3ConvertStandaloneFixedS${KVR1_3_STORAGE}Spv),\n")

        set(KVR1_3_GEMM_HEADER
            "${VULKAN_SHADER_GEN_DIR}/q5_0_int16_input_gemm_s${KVR1_3_STORAGE}.spv.hpp")
        embed_shader_variant(
            "src/libvulformer/shaders/packed_int8_input_gemm.comp"
            "kKvr1_3Q5GemmS${KVR1_3_STORAGE}Spv"
            "${KVR1_3_GEMM_HEADER}"
            "-DVULFORMER_INPUT_STORAGE=0"
            "-DVULFORMER_OUTPUT_STORAGE=${KVR1_3_STORAGE}"
            "-DQ8ACT_LOCAL_SIZE=32" "-DQ8ACT_COLUMN_TILE=2"
            "-DQ8ACT_ROW_TILE=8" "-DQ8ACT_WEIGHT_FORMAT=6"
            "-DQ8ACT_INPUT_COMPONENTS=2")
        list(APPEND Q42_VULKAN_GEN_HEADERS "${KVR1_3_GEMM_HEADER}")
        string(APPEND Q8ACT1_SHADER_INVENTORY
            "#include \"shaders/q5_0_int16_input_gemm_s${KVR1_3_STORAGE}.spv.hpp\"\n")
        string(APPEND KVR1_3_GEMM_SPANS
            "    std::span<const std::uint32_t>(kKvr1_3Q5GemmS${KVR1_3_STORAGE}Spv),\n")

        set(KVR1_7_Q5_TILED_GEMM_HEADER
            "${VULKAN_SHADER_GEN_DIR}/q5_0_int16_input_cooperative_tiled_s${KVR1_3_STORAGE}.spv.hpp")
        embed_shader_variant(
            "src/libvulformer/shaders/packed_int8_input_gemm.comp"
            "kKvr1_7Q5TiledGemmS${KVR1_3_STORAGE}Spv"
            "${KVR1_7_Q5_TILED_GEMM_HEADER}"
            "-DVULFORMER_INPUT_STORAGE=0"
            "-DVULFORMER_OUTPUT_STORAGE=${KVR1_3_STORAGE}"
            "-DQ8ACT_LOCAL_SIZE=64" "-DQ8ACT_COLUMN_TILE=2"
            "-DQ8ACT_ROW_TILE=8" "-DQ8ACT_WEIGHT_FORMAT=6"
            "-DQ8ACT_INPUT_COMPONENTS=2"
            "-DQ8ACT_COOPERATIVE_OUTPUT_TILE=16")
        list(APPEND Q42_VULKAN_GEN_HEADERS "${KVR1_7_Q5_TILED_GEMM_HEADER}")
        string(APPEND Q8ACT1_SHADER_INVENTORY
            "#include \"shaders/q5_0_int16_input_cooperative_tiled_s${KVR1_3_STORAGE}.spv.hpp\"\n")
        string(APPEND KVR1_7_Q5_TILED_GEMM_SPANS
            "    std::span<const std::uint32_t>(kKvr1_7Q5TiledGemmS${KVR1_3_STORAGE}Spv),\n")

        set(KVR1_7_Q5_DIRECT_INPUT_GEMM_HEADER
            "${VULKAN_SHADER_GEN_DIR}/q5_0_int16_direct_input_cooperative_tiled_s${KVR1_3_STORAGE}.spv.hpp")
        embed_shader_variant(
            "src/libvulformer/shaders/packed_int8_input_gemm.comp"
            "kKvr1_7Q5DirectInputTiledGemmS${KVR1_3_STORAGE}Spv"
            "${KVR1_7_Q5_DIRECT_INPUT_GEMM_HEADER}"
            "-DVULFORMER_INPUT_STORAGE=0"
            "-DVULFORMER_OUTPUT_STORAGE=${KVR1_3_STORAGE}"
            "-DQ8ACT_LOCAL_SIZE=256" "-DQ8ACT_COLUMN_TILE=2"
            "-DQ8ACT_ROW_TILE=8" "-DQ8ACT_WEIGHT_FORMAT=6"
            "-DQ8ACT_INPUT_COMPONENTS=2"
            "-DQ8ACT_COOPERATIVE_OUTPUT_TILE=64"
            "-DQ8ACT_DIRECT_FP32_INPUT=1")
        list(APPEND Q42_VULKAN_GEN_HEADERS
            "${KVR1_7_Q5_DIRECT_INPUT_GEMM_HEADER}")
        string(APPEND Q8ACT1_SHADER_INVENTORY
            "#include \"shaders/q5_0_int16_direct_input_cooperative_tiled_s${KVR1_3_STORAGE}.spv.hpp\"\n")
        string(APPEND KVR1_7_Q5_DIRECT_INPUT_GEMM_SPANS
            "    std::span<const std::uint32_t>(kKvr1_7Q5DirectInputTiledGemmS${KVR1_3_STORAGE}Spv),\n")

        set(KVR1_7_Q5_LARGE_TILED_GEMM_HEADER
            "${VULKAN_SHADER_GEN_DIR}/q5_0_int16_input_cooperative_tiled64_s${KVR1_3_STORAGE}.spv.hpp")
        embed_shader_variant(
            "src/libvulformer/shaders/packed_int8_input_gemm.comp"
            "kKvr1_7Q5LargeTiledGemmS${KVR1_3_STORAGE}Spv"
            "${KVR1_7_Q5_LARGE_TILED_GEMM_HEADER}"
            "-DVULFORMER_INPUT_STORAGE=0"
            "-DVULFORMER_OUTPUT_STORAGE=${KVR1_3_STORAGE}"
            "-DQ8ACT_LOCAL_SIZE=256" "-DQ8ACT_COLUMN_TILE=2"
            "-DQ8ACT_ROW_TILE=8" "-DQ8ACT_WEIGHT_FORMAT=6"
            "-DQ8ACT_INPUT_COMPONENTS=2"
            "-DQ8ACT_COOPERATIVE_OUTPUT_TILE=64")
        list(APPEND Q42_VULKAN_GEN_HEADERS
            "${KVR1_7_Q5_LARGE_TILED_GEMM_HEADER}")
        string(APPEND Q8ACT1_SHADER_INVENTORY
            "#include \"shaders/q5_0_int16_input_cooperative_tiled64_s${KVR1_3_STORAGE}.spv.hpp\"\n")
        string(APPEND KVR1_7_Q5_LARGE_TILED_GEMM_SPANS
            "    std::span<const std::uint32_t>(kKvr1_7Q5LargeTiledGemmS${KVR1_3_STORAGE}Spv),\n")

        set(KVR1_7_Q5_ROW24_TILED_GEMM_HEADER
            "${VULKAN_SHADER_GEN_DIR}/q5_0_int16_input_cooperative_row24_tiled64_s${KVR1_3_STORAGE}.spv.hpp")
        embed_shader_variant(
            "src/libvulformer/shaders/packed_int8_input_gemm.comp"
            "kKvr1_7Q5Row24TiledGemmS${KVR1_3_STORAGE}Spv"
            "${KVR1_7_Q5_ROW24_TILED_GEMM_HEADER}"
            "-DVULFORMER_INPUT_STORAGE=0"
            "-DVULFORMER_OUTPUT_STORAGE=${KVR1_3_STORAGE}"
            "-DQ8ACT_LOCAL_SIZE=256" "-DQ8ACT_COLUMN_TILE=2"
            "-DQ8ACT_ROW_TILE=24" "-DQ8ACT_WEIGHT_FORMAT=6"
            "-DQ8ACT_INPUT_COMPONENTS=2"
            "-DQ8ACT_COOPERATIVE_OUTPUT_TILE=64")
        list(APPEND Q42_VULKAN_GEN_HEADERS
            "${KVR1_7_Q5_ROW24_TILED_GEMM_HEADER}")
        string(APPEND Q8ACT1_SHADER_INVENTORY
            "#include \"shaders/q5_0_int16_input_cooperative_row24_tiled64_s${KVR1_3_STORAGE}.spv.hpp\"\n")
        string(APPEND KVR1_7_Q5_ROW24_TILED_GEMM_SPANS
            "    std::span<const std::uint32_t>(kKvr1_7Q5Row24TiledGemmS${KVR1_3_STORAGE}Spv),\n")

        set(KVR1_7_Q8_TILED_GEMM_HEADER
            "${VULKAN_SHADER_GEN_DIR}/q8_0_int16_input_cooperative_tiled_s${KVR1_3_STORAGE}.spv.hpp")
        embed_shader_variant(
            "src/libvulformer/shaders/packed_int8_input_gemm.comp"
            "kKvr1_7Q8TiledGemmS${KVR1_3_STORAGE}Spv"
            "${KVR1_7_Q8_TILED_GEMM_HEADER}"
            "-DVULFORMER_INPUT_STORAGE=0"
            "-DVULFORMER_OUTPUT_STORAGE=${KVR1_3_STORAGE}"
            "-DQ8ACT_LOCAL_SIZE=64" "-DQ8ACT_COLUMN_TILE=2"
            "-DQ8ACT_ROW_TILE=8" "-DQ8ACT_WEIGHT_FORMAT=8"
            "-DQ8ACT_INPUT_COMPONENTS=2"
            "-DQ8ACT_COOPERATIVE_OUTPUT_TILE=16")
        list(APPEND Q42_VULKAN_GEN_HEADERS "${KVR1_7_Q8_TILED_GEMM_HEADER}")
        string(APPEND Q8ACT1_SHADER_INVENTORY
            "#include \"shaders/q8_0_int16_input_cooperative_tiled_s${KVR1_3_STORAGE}.spv.hpp\"\n")
        string(APPEND KVR1_7_Q8_TILED_GEMM_SPANS
            "    std::span<const std::uint32_t>(kKvr1_7Q8TiledGemmS${KVR1_3_STORAGE}Spv),\n")

        set(KVR1_7_Q4_K_LARGE_TILED_GEMM_HEADER
            "${VULKAN_SHADER_GEN_DIR}/q4_k_int16_input_cooperative_tiled64_s${KVR1_3_STORAGE}.spv.hpp")
        embed_shader_variant(
            "src/libvulformer/shaders/packed_int8_input_gemm.comp"
            "kKvr1_7Q4_KLargeTiledGemmS${KVR1_3_STORAGE}Spv"
            "${KVR1_7_Q4_K_LARGE_TILED_GEMM_HEADER}"
            "-DVULFORMER_INPUT_STORAGE=0"
            "-DVULFORMER_OUTPUT_STORAGE=${KVR1_3_STORAGE}"
            "-DQ8ACT_LOCAL_SIZE=256" "-DQ8ACT_COLUMN_TILE=2"
            "-DQ8ACT_ROW_TILE=8" "-DQ8ACT_WEIGHT_FORMAT=12"
            "-DQ8ACT_INPUT_COMPONENTS=2"
            "-DQ8ACT_COOPERATIVE_OUTPUT_TILE=64")
        list(APPEND Q42_VULKAN_GEN_HEADERS
            "${KVR1_7_Q4_K_LARGE_TILED_GEMM_HEADER}")
        string(APPEND Q8ACT1_SHADER_INVENTORY
            "#include \"shaders/q4_k_int16_input_cooperative_tiled64_s${KVR1_3_STORAGE}.spv.hpp\"\n")
        string(APPEND KVR1_7_Q4_K_LARGE_TILED_GEMM_SPANS
            "    std::span<const std::uint32_t>(kKvr1_7Q4_KLargeTiledGemmS${KVR1_3_STORAGE}Spv),\n")

        foreach(KVR1_7_K_FORMAT IN ITEMS "Q4_K,12,q4_k" "Q6_K,14,q6_k")
            string(REPLACE "," ";" KVR1_7_K_FIELDS "${KVR1_7_K_FORMAT}")
            list(GET KVR1_7_K_FIELDS 0 KVR1_7_K_SYMBOL)
            list(GET KVR1_7_K_FIELDS 1 KVR1_7_K_CODE)
            list(GET KVR1_7_K_FIELDS 2 KVR1_7_K_STEM)
            set(KVR1_7_K_TILED_GEMM_HEADER
                "${VULKAN_SHADER_GEN_DIR}/${KVR1_7_K_STEM}_int16_input_cooperative_tiled_s${KVR1_3_STORAGE}.spv.hpp")
            embed_shader_variant(
                "src/libvulformer/shaders/packed_int8_input_gemm.comp"
                "kKvr1_7${KVR1_7_K_SYMBOL}TiledGemmS${KVR1_3_STORAGE}Spv"
                "${KVR1_7_K_TILED_GEMM_HEADER}"
                "-DVULFORMER_INPUT_STORAGE=0"
                "-DVULFORMER_OUTPUT_STORAGE=${KVR1_3_STORAGE}"
                "-DQ8ACT_LOCAL_SIZE=64" "-DQ8ACT_COLUMN_TILE=2"
                "-DQ8ACT_ROW_TILE=8" "-DQ8ACT_WEIGHT_FORMAT=${KVR1_7_K_CODE}"
                "-DQ8ACT_INPUT_COMPONENTS=2"
                "-DQ8ACT_COOPERATIVE_OUTPUT_TILE=16")
            list(APPEND Q42_VULKAN_GEN_HEADERS
                "${KVR1_7_K_TILED_GEMM_HEADER}")
            string(APPEND Q8ACT1_SHADER_INVENTORY
                "#include \"shaders/${KVR1_7_K_STEM}_int16_input_cooperative_tiled_s${KVR1_3_STORAGE}.spv.hpp\"\n")
            string(APPEND KVR1_7_${KVR1_7_K_SYMBOL}_TILED_GEMM_SPANS
                "    std::span<const std::uint32_t>(kKvr1_7${KVR1_7_K_SYMBOL}TiledGemmS${KVR1_3_STORAGE}Spv),\n")
        endforeach()
    endforeach()
    # Direct standalone conversion carries both complete pointers in push data.
    set(KVR1_3_CONVERT_DIRECT_HEADER
        "${VULKAN_SHADER_GEN_DIR}/packed_int16_input_convert_direct.spv.hpp")
    embed_shader_variant(
        "src/libvulformer/shaders/packed_int16_input_convert.comp"
        "kKvr1_3ConvertDirectSpv"
        "${KVR1_3_CONVERT_DIRECT_HEADER}"
        "-DVULFORMER_INPUT_STORAGE=0"
        "-DVULFORMER_OUTPUT_STORAGE=0"
        "-DVULFORMER_FIXED_STORAGE_PRIMARY=1"
        "-DVULFORMER_CONVERSION_DIRECT=1")
    list(APPEND Q42_VULKAN_GEN_HEADERS "${KVR1_3_CONVERT_DIRECT_HEADER}")
    string(APPEND Q8ACT1_SHADER_INVENTORY
        "#include \"shaders/packed_int16_input_convert_direct.spv.hpp\"\n")
    string(APPEND Q8ACT1_SHADER_INVENTORY
        "inline const std::array<std::span<const std::uint32_t>, 4> kKvr1_3ConvertFixedModules{{\n${KVR1_3_CONVERT_FIXED_SPANS}}};\n")
    string(APPEND Q8ACT1_SHADER_INVENTORY
        "inline const std::array<std::span<const std::uint32_t>, 4> kKvr1_3ConvertStandaloneFixedModules{{\n${KVR1_3_CONVERT_STANDALONE_FIXED_SPANS}}};\n")
    string(APPEND Q8ACT1_SHADER_INVENTORY
        "inline const std::array<std::span<const std::uint32_t>, 4> kKvr1_3Q5GemmModules{{\n${KVR1_3_GEMM_SPANS}}};\n")
    string(APPEND Q8ACT1_SHADER_INVENTORY
        "inline const std::array<std::span<const std::uint32_t>, 4> kKvr1_7Q5TiledGemmModules{{\n${KVR1_7_Q5_TILED_GEMM_SPANS}}};\n")
    string(APPEND Q8ACT1_SHADER_INVENTORY
        "inline const std::array<std::span<const std::uint32_t>, 4> kKvr1_7Q5DirectInputTiledGemmModules{{\n${KVR1_7_Q5_DIRECT_INPUT_GEMM_SPANS}}};\n")
    string(APPEND Q8ACT1_SHADER_INVENTORY
        "inline const std::array<std::span<const std::uint32_t>, 4> kKvr1_7Q5LargeTiledGemmModules{{\n${KVR1_7_Q5_LARGE_TILED_GEMM_SPANS}}};\n")
    string(APPEND Q8ACT1_SHADER_INVENTORY
        "inline const std::array<std::span<const std::uint32_t>, 4> kKvr1_7Q5Row24TiledGemmModules{{\n${KVR1_7_Q5_ROW24_TILED_GEMM_SPANS}}};\n")
    string(APPEND Q8ACT1_SHADER_INVENTORY
        "inline const std::array<std::span<const std::uint32_t>, 4> kKvr1_7Q8TiledGemmModules{{\n${KVR1_7_Q8_TILED_GEMM_SPANS}}};\n")
    string(APPEND Q8ACT1_SHADER_INVENTORY
        "inline const std::array<std::span<const std::uint32_t>, 4> kKvr1_7Q4_KTiledGemmModules{{\n${KVR1_7_Q4_K_TILED_GEMM_SPANS}}};\n")
    string(APPEND Q8ACT1_SHADER_INVENTORY
        "inline const std::array<std::span<const std::uint32_t>, 4> kKvr1_7Q4_KLargeTiledGemmModules{{\n${KVR1_7_Q4_K_LARGE_TILED_GEMM_SPANS}}};\n")
    string(APPEND Q8ACT1_SHADER_INVENTORY
        "inline const std::array<std::span<const std::uint32_t>, 4> kKvr1_7Q6_KTiledGemmModules{{\n${KVR1_7_Q6_K_TILED_GEMM_SPANS}}};\n")
    # KVR1.5 shares the accepted block-32 converter and two-component dot
    # mechanism across every remaining packed-weight consumer. The array order
    # is Q8_0, Q4_0, Q5_1, Q6_K, Q4_K, Q5_K, MXFP4, Q3_K, IQ4_NL, IQ4_XS.
    set(KVR1_5_FORMAT_STEMS q8_0 q4_0 q5_1 q6_k q4_k q5_k mxfp4 q3_k iq4_nl iq4_xs)
    set(KVR1_5_FORMAT_SYMBOLS Q8_0 Q4_0 Q5_1 Q6_K Q4_K Q5_K Mxfp4 Q3_K IQ4_NL IQ4_XS)
    set(KVR1_5_FORMAT_CODES 8 2 7 14 12 13 39 11 20 23)
    foreach(KVR1_5_FORMAT_INDEX RANGE 0 9)
        list(GET KVR1_5_FORMAT_STEMS ${KVR1_5_FORMAT_INDEX} KVR1_5_STEM)
        list(GET KVR1_5_FORMAT_SYMBOLS ${KVR1_5_FORMAT_INDEX} KVR1_5_SYMBOL)
        list(GET KVR1_5_FORMAT_CODES ${KVR1_5_FORMAT_INDEX} KVR1_5_CODE)
        set(KVR1_5_FORMAT_SPANS "")
        foreach(KVR1_5_STORAGE RANGE 0 3)
            set(KVR1_5_GEMM_HEADER
                "${VULKAN_SHADER_GEN_DIR}/${KVR1_5_STEM}_int16_input_gemm_s${KVR1_5_STORAGE}.spv.hpp")
            embed_shader_variant(
                "src/libvulformer/shaders/packed_int8_input_gemm.comp"
                "kKvr1_5${KVR1_5_SYMBOL}GemmS${KVR1_5_STORAGE}Spv"
                "${KVR1_5_GEMM_HEADER}"
                "-DVULFORMER_INPUT_STORAGE=0"
                "-DVULFORMER_OUTPUT_STORAGE=${KVR1_5_STORAGE}"
                "-DQ8ACT_LOCAL_SIZE=32" "-DQ8ACT_COLUMN_TILE=2"
                "-DQ8ACT_ROW_TILE=8" "-DQ8ACT_WEIGHT_FORMAT=${KVR1_5_CODE}"
                "-DQ8ACT_INPUT_COMPONENTS=2")
            list(APPEND Q42_VULKAN_GEN_HEADERS "${KVR1_5_GEMM_HEADER}")
            string(APPEND Q8ACT1_SHADER_INVENTORY
                "#include \"shaders/${KVR1_5_STEM}_int16_input_gemm_s${KVR1_5_STORAGE}.spv.hpp\"\n")
            string(APPEND KVR1_5_FORMAT_SPANS
                "      std::span<const std::uint32_t>(kKvr1_5${KVR1_5_SYMBOL}GemmS${KVR1_5_STORAGE}Spv),\n")
        endforeach()
        string(APPEND KVR1_5_GEMM_SPANS
            "    std::array<std::span<const std::uint32_t>, 4>{{\n${KVR1_5_FORMAT_SPANS}    }},\n")
    endforeach()
    string(APPEND Q8ACT1_SHADER_INVENTORY
        "inline const std::array<std::array<std::span<const std::uint32_t>, 4>, 10> kKvr1_5GemmModules{{\n${KVR1_5_GEMM_SPANS}}};\n")
    # Wider register tiles share the same decoder and INT16 consumer. Only
    # compiled candidates are enumerated by the ordinary tuner.
    set(ROW16_FORMATS Q4_K Q6_K Q3_K Q5_0 Q5_1 Q5_K Q8_0 IQ4_NL IQ4_XS)
    set(ROW16_FORMAT_CODES 12 14 11 6 7 13 8 20 23)
    foreach(ROW16_INDEX RANGE 0 8)
        list(GET ROW16_FORMATS ${ROW16_INDEX} ROW16_FORMAT)
        list(GET ROW16_FORMAT_CODES ${ROW16_INDEX} ROW16_CODE)
        set(ROW16_FORMAT_SPANS "")
        foreach(ROW16_STORAGE RANGE 0 3)
            set(ROW16_STEM "${ROW16_FORMAT}_int16_row16_s${ROW16_STORAGE}")
            set(ROW16_SYMBOL "k${ROW16_FORMAT}Int16Row16S${ROW16_STORAGE}Spv")
            set(ROW16_HEADER "${VULKAN_SHADER_GEN_DIR}/${ROW16_STEM}.spv.hpp")
            embed_shader_variant(
                "src/libvulformer/shaders/packed_int8_input_gemm.comp"
                "${ROW16_SYMBOL}" "${ROW16_HEADER}"
                "-DVULFORMER_INPUT_STORAGE=0"
                "-DVULFORMER_OUTPUT_STORAGE=${ROW16_STORAGE}"
                "-DQ8ACT_LOCAL_SIZE=32" "-DQ8ACT_COLUMN_TILE=2"
                "-DQ8ACT_ROW_TILE=16" "-DQ8ACT_WEIGHT_FORMAT=${ROW16_CODE}"
                "-DQ8ACT_INPUT_COMPONENTS=2")
            list(APPEND Q42_VULKAN_GEN_HEADERS "${ROW16_HEADER}")
            string(APPEND Q8ACT1_SHADER_INVENTORY
                "#include \"shaders/${ROW16_STEM}.spv.hpp\"\n")
            string(APPEND ROW16_FORMAT_SPANS
                "      std::span<const std::uint32_t>(${ROW16_SYMBOL}),\n")
        endforeach()
        string(APPEND ROW16_GEMM_SPANS
            "    std::array<std::span<const std::uint32_t>, 4>{{\n${ROW16_FORMAT_SPANS}    }},\n")
    endforeach()
    string(APPEND Q8ACT1_SHADER_INVENTORY
        "inline const std::array<std::array<std::span<const std::uint32_t>, 4>, 9> kInt16Row16GemmModules{{\n${ROW16_GEMM_SPANS}}};\n")
    # M1V ordinary M=1 candidates reuse the accepted block-32 converter and
    # weight decoder. Keep row-eight modules beside them for matched fallback.
    set(M1V1_FORMAT_STEMS q4_k q6_k q5_0 q8_0 q4_0 q5_1 q3_k q5_k mxfp4 iq4_nl iq4_xs)
    set(M1V1_FORMAT_SYMBOLS Q4_K Q6_K Q5_0 Q8_0 Q4_0 Q5_1 Q3_K Q5_K Mxfp4 IQ4_NL IQ4_XS)
    set(M1V1_FORMAT_CODES 12 14 6 8 2 7 11 13 39 20 23)
    set(M1V1_GEMM_SPANS "")
    foreach(M1V1_FORMAT_INDEX RANGE 0 10)
        list(GET M1V1_FORMAT_STEMS ${M1V1_FORMAT_INDEX} M1V1_STEM)
        list(GET M1V1_FORMAT_SYMBOLS ${M1V1_FORMAT_INDEX} M1V1_SYMBOL)
        list(GET M1V1_FORMAT_CODES ${M1V1_FORMAT_INDEX} M1V1_CODE)
        set(M1V1_FORMAT_SPANS "")
        foreach(M1V1_STORAGE RANGE 0 3)
            set(M1V1_HEADER
                "${VULKAN_SHADER_GEN_DIR}/${M1V1_STEM}_int16_input_row1_s${M1V1_STORAGE}.spv.hpp")
            embed_shader_variant(
                "src/libvulformer/shaders/packed_int8_input_gemm.comp"
                "kM1V1${M1V1_SYMBOL}Row1S${M1V1_STORAGE}Spv"
                "${M1V1_HEADER}"
                "-DVULFORMER_INPUT_STORAGE=0"
                "-DVULFORMER_OUTPUT_STORAGE=${M1V1_STORAGE}"
                "-DQ8ACT_LOCAL_SIZE=32" "-DQ8ACT_COLUMN_TILE=2"
                "-DQ8ACT_ROW_TILE=1" "-DQ8ACT_WEIGHT_FORMAT=${M1V1_CODE}"
                "-DQ8ACT_INPUT_COMPONENTS=2")
            list(APPEND Q42_VULKAN_GEN_HEADERS "${M1V1_HEADER}")
            string(APPEND Q8ACT1_SHADER_INVENTORY
                "#include \"shaders/${M1V1_STEM}_int16_input_row1_s${M1V1_STORAGE}.spv.hpp\"\n")
            string(APPEND M1V1_FORMAT_SPANS
                "      std::span<const std::uint32_t>(kM1V1${M1V1_SYMBOL}Row1S${M1V1_STORAGE}Spv),\n")
        endforeach()
        string(APPEND M1V1_GEMM_SPANS
            "    std::array<std::span<const std::uint32_t>, 4>{{\n${M1V1_FORMAT_SPANS}    }},\n")
    endforeach()
    string(APPEND Q8ACT1_SHADER_INVENTORY
        "inline const std::array<std::array<std::span<const std::uint32_t>, 4>, 11> kM1V1Row1GemmModules{{\n${M1V1_GEMM_SPANS}}};\n")
    set(M1V2_COLUMN1_GEMM_SPANS "")
    foreach(M1V2_FORMAT_INDEX RANGE 0 1)
        list(GET M1V1_FORMAT_STEMS ${M1V2_FORMAT_INDEX} M1V2_STEM)
        list(GET M1V1_FORMAT_SYMBOLS ${M1V2_FORMAT_INDEX} M1V2_SYMBOL)
        list(GET M1V1_FORMAT_CODES ${M1V2_FORMAT_INDEX} M1V2_CODE)
        set(M1V2_FORMAT_SPANS "")
        foreach(M1V2_STORAGE RANGE 0 3)
            set(M1V2_HEADER
                "${VULKAN_SHADER_GEN_DIR}/${M1V2_STEM}_int16_input_row1_column1_s${M1V2_STORAGE}.spv.hpp")
            embed_shader_variant(
                "src/libvulformer/shaders/packed_int8_input_gemm.comp"
                "kM1V2${M1V2_SYMBOL}Row1Column1S${M1V2_STORAGE}Spv"
                "${M1V2_HEADER}"
                "-DVULFORMER_INPUT_STORAGE=0"
                "-DVULFORMER_OUTPUT_STORAGE=${M1V2_STORAGE}"
                "-DQ8ACT_LOCAL_SIZE=32" "-DQ8ACT_COLUMN_TILE=1"
                "-DQ8ACT_ROW_TILE=1" "-DQ8ACT_WEIGHT_FORMAT=${M1V2_CODE}"
                "-DQ8ACT_INPUT_COMPONENTS=2")
            list(APPEND Q42_VULKAN_GEN_HEADERS "${M1V2_HEADER}")
            string(APPEND Q8ACT1_SHADER_INVENTORY
                "#include \"shaders/${M1V2_STEM}_int16_input_row1_column1_s${M1V2_STORAGE}.spv.hpp\"\n")
            string(APPEND M1V2_FORMAT_SPANS
                "      std::span<const std::uint32_t>(kM1V2${M1V2_SYMBOL}Row1Column1S${M1V2_STORAGE}Spv),\n")
        endforeach()
        string(APPEND M1V2_COLUMN1_GEMM_SPANS
            "    std::array<std::span<const std::uint32_t>, 4>{{\n${M1V2_FORMAT_SPANS}    }},\n")
    endforeach()
    string(APPEND Q8ACT1_SHADER_INVENTORY
        "inline const std::array<std::array<std::span<const std::uint32_t>, 4>, 2> kM1V2Row1Column1GemmModules{{\n${M1V2_COLUMN1_GEMM_SPANS}}};\n")
    set(M1V2_LOCAL64_GEMM_SPANS "")
    foreach(M1V2_FORMAT_INDEX RANGE 0 1)
        list(GET M1V1_FORMAT_STEMS ${M1V2_FORMAT_INDEX} M1V2_STEM)
        list(GET M1V1_FORMAT_SYMBOLS ${M1V2_FORMAT_INDEX} M1V2_SYMBOL)
        list(GET M1V1_FORMAT_CODES ${M1V2_FORMAT_INDEX} M1V2_CODE)
        set(M1V2_FORMAT_SPANS "")
        foreach(M1V2_STORAGE RANGE 0 3)
            set(M1V2_HEADER
                "${VULKAN_SHADER_GEN_DIR}/${M1V2_STEM}_int16_input_row1_local64_s${M1V2_STORAGE}.spv.hpp")
            embed_shader_variant(
                "src/libvulformer/shaders/packed_int8_input_gemm.comp"
                "kM1V2${M1V2_SYMBOL}Row1Local64S${M1V2_STORAGE}Spv"
                "${M1V2_HEADER}"
                "-DVULFORMER_INPUT_STORAGE=0"
                "-DVULFORMER_OUTPUT_STORAGE=${M1V2_STORAGE}"
                "-DQ8ACT_LOCAL_SIZE=64" "-DQ8ACT_COLUMN_TILE=2"
                "-DQ8ACT_ROW_TILE=1" "-DQ8ACT_WEIGHT_FORMAT=${M1V2_CODE}"
                "-DQ8ACT_INPUT_COMPONENTS=2")
            list(APPEND Q42_VULKAN_GEN_HEADERS "${M1V2_HEADER}")
            string(APPEND Q8ACT1_SHADER_INVENTORY
                "#include \"shaders/${M1V2_STEM}_int16_input_row1_local64_s${M1V2_STORAGE}.spv.hpp\"\n")
            string(APPEND M1V2_FORMAT_SPANS
                "      std::span<const std::uint32_t>(kM1V2${M1V2_SYMBOL}Row1Local64S${M1V2_STORAGE}Spv),\n")
        endforeach()
        string(APPEND M1V2_LOCAL64_GEMM_SPANS
            "    std::array<std::span<const std::uint32_t>, 4>{{\n${M1V2_FORMAT_SPANS}    }},\n")
    endforeach()
    string(APPEND Q8ACT1_SHADER_INVENTORY
        "inline const std::array<std::array<std::span<const std::uint32_t>, 4>, 2> kM1V2Row1Local64GemmModules{{\n${M1V2_LOCAL64_GEMM_SPANS}}};\n")
    set(M1V2_LOCAL128_GEMM_SPANS "")
    foreach(M1V2_FORMAT_INDEX IN ITEMS 0 1 7)
        list(GET M1V1_FORMAT_STEMS ${M1V2_FORMAT_INDEX} M1V2_STEM)
        list(GET M1V1_FORMAT_SYMBOLS ${M1V2_FORMAT_INDEX} M1V2_SYMBOL)
        list(GET M1V1_FORMAT_CODES ${M1V2_FORMAT_INDEX} M1V2_CODE)
        set(M1V2_FORMAT_SPANS "")
        foreach(M1V2_STORAGE RANGE 0 3)
            set(M1V2_HEADER
                "${VULKAN_SHADER_GEN_DIR}/${M1V2_STEM}_int16_input_row1_local128_s${M1V2_STORAGE}.spv.hpp")
            embed_shader_variant(
                "src/libvulformer/shaders/packed_int8_input_gemm.comp"
                "kM1V2${M1V2_SYMBOL}Row1Local128S${M1V2_STORAGE}Spv"
                "${M1V2_HEADER}"
                "-DVULFORMER_INPUT_STORAGE=0"
                "-DVULFORMER_OUTPUT_STORAGE=${M1V2_STORAGE}"
                "-DQ8ACT_LOCAL_SIZE=128" "-DQ8ACT_COLUMN_TILE=2"
                "-DQ8ACT_ROW_TILE=1" "-DQ8ACT_WEIGHT_FORMAT=${M1V2_CODE}"
                "-DQ8ACT_INPUT_COMPONENTS=2")
            list(APPEND Q42_VULKAN_GEN_HEADERS "${M1V2_HEADER}")
            string(APPEND Q8ACT1_SHADER_INVENTORY
                "#include \"shaders/${M1V2_STEM}_int16_input_row1_local128_s${M1V2_STORAGE}.spv.hpp\"\n")
            string(APPEND M1V2_FORMAT_SPANS
                "      std::span<const std::uint32_t>(kM1V2${M1V2_SYMBOL}Row1Local128S${M1V2_STORAGE}Spv),\n")
        endforeach()
        string(APPEND M1V2_LOCAL128_GEMM_SPANS
            "    std::array<std::span<const std::uint32_t>, 4>{{\n${M1V2_FORMAT_SPANS}    }},\n")
    endforeach()
    string(APPEND Q8ACT1_SHADER_INVENTORY
        "inline const std::array<std::array<std::span<const std::uint32_t>, 4>, 3> kM1V2Row1Local128GemmModules{{\n${M1V2_LOCAL128_GEMM_SPANS}}};\n")
    # Use the existing GGUF codes for both wide families. Emit the module
    # lookup next to the compiled artifacts so an ID cannot select another
    # format's decoder just because the workgroup shapes happen to match.
    function(packed_gemm_format_code FORMAT OUTPUT)
        list(FIND M1V1_FORMAT_SYMBOLS "${FORMAT}" INDEX)
        if(INDEX EQUAL -1)
            message(FATAL_ERROR "Missing packed GEMM code for ${FORMAT}")
        endif()
        list(GET M1V1_FORMAT_CODES ${INDEX} CODE)
        set(${OUTPUT} "${CODE}" PARENT_SCOPE)
    endfunction()
    set(PACKED_PREFILL_MODULE_CASES "")
    set(PACKED_PREFILL_FORMATS Q4_K Q6_K Q5_K Q4_0 Q8_0 Q5_0 Q5_1)
    foreach(K_BLOCK_TILE IN ITEMS Row4 Matrix16x64 Matrix16x64Local64 RegisterTile32x64 RegisterTile64x64)
        set(K_BLOCK_LOCAL_SIZE 32)
        set(K_BLOCK_FORMATS Q4_K Q5_K)
        if(K_BLOCK_TILE STREQUAL "Matrix16x64Local64")
            set(K_BLOCK_LOCAL_SIZE 64)
            list(APPEND K_BLOCK_FORMATS Q6_K)
        endif()
        if(K_BLOCK_TILE MATCHES "^RegisterTile")
            set(K_BLOCK_FORMATS ${PACKED_PREFILL_FORMATS} IQ4_NL IQ4_XS)
            set(K_BLOCK_LOCAL_SIZE 128)
            set(K_BLOCK_ROWS 1)
            set(K_BLOCK_TILE_FLAGS --target-env vulkan1.3 "-DQ8ACT_WIDE_REGISTER_TILE=1")
            if(K_BLOCK_TILE STREQUAL "RegisterTile32x64")
                list(REMOVE_ITEM K_BLOCK_FORMATS Q6_K)
            else()
                list(APPEND K_BLOCK_TILE_FLAGS "-DQ8ACT_REGISTER_ROWS_64=1")
            endif()
        elseif(K_BLOCK_TILE STREQUAL "Row4")
            set(K_BLOCK_ROWS 4)
            set(K_BLOCK_TILE_FLAGS "")
        else()
            set(K_BLOCK_ROWS 16)
            set(K_BLOCK_TILE_FLAGS --target-env vulkan1.3 "-DQ8ACT_COOPERATIVE_MATRIX=1")
        endif()
        foreach(K_BLOCK_FORMAT IN LISTS K_BLOCK_FORMATS)
            packed_gemm_format_code("${K_BLOCK_FORMAT}" K_BLOCK_CODE)
            set(K_BLOCK_FORMAT_FLAGS ${K_BLOCK_TILE_FLAGS})
            if(K_BLOCK_TILE STREQUAL "RegisterTile64x64" AND K_BLOCK_FORMAT MATCHES "^Q[45]_K$")
                list(APPEND K_BLOCK_FORMAT_FLAGS "-DQ8ACT_PAIRED_REGISTER_WEIGHTS=1")
            endif()
            if(K_BLOCK_TILE MATCHES "^RegisterTile")
                string(APPEND PACKED_PREFILL_MODULE_CASES
                    "  case VulkanKernelId::Quantized${K_BLOCK_FORMAT}Int16${K_BLOCK_TILE}: return k${K_BLOCK_FORMAT}Int16${K_BLOCK_TILE}GemmModules[output];\n")
            endif()
            set(K_BLOCK_FORMAT_SPANS "")
            foreach(K_BLOCK_OUTPUT RANGE 0 3)
                set(K_BLOCK_STEM "${K_BLOCK_FORMAT}_int16_${K_BLOCK_TILE}_s${K_BLOCK_OUTPUT}")
                set(K_BLOCK_SYMBOL "k${K_BLOCK_FORMAT}Int16${K_BLOCK_TILE}S${K_BLOCK_OUTPUT}Spv")
                set(K_BLOCK_HEADER "${VULKAN_SHADER_GEN_DIR}/${K_BLOCK_STEM}.spv.hpp")
                embed_shader_variant(
                    "src/libvulformer/shaders/packed_int8_input_gemm.comp"
                    "${K_BLOCK_SYMBOL}" "${K_BLOCK_HEADER}"
                    "-DVULFORMER_INPUT_STORAGE=0"
                    "-DVULFORMER_OUTPUT_STORAGE=${K_BLOCK_OUTPUT}"
                    "-DQ8ACT_LOCAL_SIZE=${K_BLOCK_LOCAL_SIZE}" "-DQ8ACT_COLUMN_TILE=2"
                    "-DQ8ACT_ROW_TILE=${K_BLOCK_ROWS}" "-DQ8ACT_WEIGHT_FORMAT=${K_BLOCK_CODE}"
                    "-DQ8ACT_INPUT_COMPONENTS=2" ${K_BLOCK_FORMAT_FLAGS})
                list(APPEND Q42_VULKAN_GEN_HEADERS "${K_BLOCK_HEADER}")
                string(APPEND Q8ACT1_SHADER_INVENTORY
                    "#include \"shaders/${K_BLOCK_STEM}.spv.hpp\"\n")
                string(APPEND K_BLOCK_FORMAT_SPANS
                    "    std::span<const std::uint32_t>(${K_BLOCK_SYMBOL}),\n")
            endforeach()
            string(APPEND Q8ACT1_SHADER_INVENTORY
                "inline const std::array<std::span<const std::uint32_t>, 4> k${K_BLOCK_FORMAT}Int16${K_BLOCK_TILE}GemmModules{{\n${K_BLOCK_FORMAT_SPANS}}};\n")
        endforeach()
    endforeach()
    set(KVR1_3_DIAGNOSTIC_GEMM_HEADER
        "${VULKAN_SHADER_GEN_DIR}/q5_0_int16_input_gemm_diagnostic.spv.hpp")
    embed_shader_variant(
        "src/libvulformer/shaders/packed_int8_input_gemm.comp"
        "kKvr1_3Q5GemmDiagnosticSpv"
        "${KVR1_3_DIAGNOSTIC_GEMM_HEADER}"
        "-DVULFORMER_INPUT_STORAGE=0"
        "-DVULFORMER_OUTPUT_STORAGE=0"
        "-DQ8ACT_LOCAL_SIZE=32" "-DQ8ACT_COLUMN_TILE=2"
        "-DQ8ACT_ROW_TILE=8" "-DQ8ACT_WEIGHT_FORMAT=6"
        "-DQ8ACT_INPUT_COMPONENTS=2"
        "-DQ8ACT_CAPTURE_INTEGER_PARTIALS=1")
    list(APPEND Q42_VULKAN_GEN_HEADERS
        "${KVR1_3_DIAGNOSTIC_GEMM_HEADER}")
    string(APPEND Q8ACT1_SHADER_INVENTORY
        "#include \"shaders/q5_0_int16_input_gemm_diagnostic.spv.hpp\"\n")
    string(APPEND Q8ACT1_SHADER_INVENTORY
        "inline constexpr std::span<const std::uint32_t> kKvr1_3Q5GemmDiagnostic{kKvr1_3Q5GemmDiagnosticSpv};\n")
    # Q8EXT1 changes only the weight decoder; the same converted-input layout,
    # row/column tile, descriptor plan, and completion owner are retained.
    foreach(Q8EXT1_STORAGE RANGE 0 3)
        set(Q8EXT1_GEMM_STEM "q8_0_int8_input_gemm_s${Q8EXT1_STORAGE}")
        set(Q8EXT1_GEMM_SYMBOL "kQ8Ext1Q8_0GemmS${Q8EXT1_STORAGE}Spv")
        set(Q8EXT1_GEMM_HEADER
            "${VULKAN_SHADER_GEN_DIR}/${Q8EXT1_GEMM_STEM}.spv.hpp")
        embed_shader_variant(
            "src/libvulformer/shaders/packed_int8_input_gemm.comp"
            "${Q8EXT1_GEMM_SYMBOL}" "${Q8EXT1_GEMM_HEADER}"
            "-DVULFORMER_INPUT_STORAGE=0"
            "-DVULFORMER_OUTPUT_STORAGE=${Q8EXT1_STORAGE}"
            "-DQ8ACT_LOCAL_SIZE=32" "-DQ8ACT_COLUMN_TILE=2"
            "-DQ8ACT_ROW_TILE=8" "-DQ8ACT_WEIGHT_FORMAT=8")
        list(APPEND Q42_VULKAN_GEN_HEADERS "${Q8EXT1_GEMM_HEADER}")
        string(APPEND Q8ACT1_SHADER_INVENTORY
            "#include \"shaders/${Q8EXT1_GEMM_STEM}.spv.hpp\"\n")
        string(APPEND Q8EXT1_GEMM_SPANS
            "    std::span<const std::uint32_t>(${Q8EXT1_GEMM_SYMBOL}),\n")
    endforeach()
    string(APPEND Q8ACT1_SHADER_INVENTORY
        "inline const std::array<std::span<const std::uint32_t>, 4> kQ8Ext1Q8_0GemmModules{{\n${Q8EXT1_GEMM_SPANS}}};\n")
    # Q4_0 reuses the same conversion, descriptor, and reduction ownership;
    # only its signed-nibble weight decoder changes.
    foreach(Q8EXT2_STORAGE RANGE 0 3)
        set(Q8EXT2_GEMM_STEM "q4_0_int8_input_gemm_s${Q8EXT2_STORAGE}")
        set(Q8EXT2_GEMM_SYMBOL "kQ8Ext2Q4_0GemmS${Q8EXT2_STORAGE}Spv")
        set(Q8EXT2_GEMM_HEADER
            "${VULKAN_SHADER_GEN_DIR}/${Q8EXT2_GEMM_STEM}.spv.hpp")
        embed_shader_variant(
            "src/libvulformer/shaders/packed_int8_input_gemm.comp"
            "${Q8EXT2_GEMM_SYMBOL}" "${Q8EXT2_GEMM_HEADER}"
            "-DVULFORMER_INPUT_STORAGE=0"
            "-DVULFORMER_OUTPUT_STORAGE=${Q8EXT2_STORAGE}"
            "-DQ8ACT_LOCAL_SIZE=32" "-DQ8ACT_COLUMN_TILE=2"
            "-DQ8ACT_ROW_TILE=8" "-DQ8ACT_WEIGHT_FORMAT=2")
        list(APPEND Q42_VULKAN_GEN_HEADERS "${Q8EXT2_GEMM_HEADER}")
        string(APPEND Q8ACT1_SHADER_INVENTORY
            "#include \"shaders/${Q8EXT2_GEMM_STEM}.spv.hpp\"\n")
        string(APPEND Q8EXT2_GEMM_SPANS
            "    std::span<const std::uint32_t>(${Q8EXT2_GEMM_SYMBOL}),\n")
    endforeach()
    string(APPEND Q8ACT1_SHADER_INVENTORY
        "inline const std::array<std::span<const std::uint32_t>, 4> kQ8Ext2Q4_0GemmModules{{\n${Q8EXT2_GEMM_SPANS}}};\n")
    # Q5_1 adds an affine-minimum correction inside the common converted-input
    # GEMM; the converter and operation-lifetime descriptors are unchanged.
    foreach(Q8EXT3_STORAGE RANGE 0 3)
        set(Q8EXT3_GEMM_STEM "q5_1_int8_input_gemm_s${Q8EXT3_STORAGE}")
        set(Q8EXT3_GEMM_SYMBOL "kQ8Ext3Q5_1GemmS${Q8EXT3_STORAGE}Spv")
        set(Q8EXT3_GEMM_HEADER
            "${VULKAN_SHADER_GEN_DIR}/${Q8EXT3_GEMM_STEM}.spv.hpp")
        embed_shader_variant(
            "src/libvulformer/shaders/packed_int8_input_gemm.comp"
            "${Q8EXT3_GEMM_SYMBOL}" "${Q8EXT3_GEMM_HEADER}"
            "-DVULFORMER_INPUT_STORAGE=0"
            "-DVULFORMER_OUTPUT_STORAGE=${Q8EXT3_STORAGE}"
            "-DQ8ACT_LOCAL_SIZE=32" "-DQ8ACT_COLUMN_TILE=2"
            "-DQ8ACT_ROW_TILE=8" "-DQ8ACT_WEIGHT_FORMAT=7")
        list(APPEND Q42_VULKAN_GEN_HEADERS "${Q8EXT3_GEMM_HEADER}")
        string(APPEND Q8ACT1_SHADER_INVENTORY
            "#include \"shaders/${Q8EXT3_GEMM_STEM}.spv.hpp\"\n")
        string(APPEND Q8EXT3_GEMM_SPANS
            "    std::span<const std::uint32_t>(${Q8EXT3_GEMM_SYMBOL}),\n")
    endforeach()
    string(APPEND Q8ACT1_SHADER_INVENTORY
        "inline const std::array<std::span<const std::uint32_t>, 4> kQ8Ext3Q5_1GemmModules{{\n${Q8EXT3_GEMM_SPANS}}};\n")
    # Q6_K consumes two signed 16-weight scales for each existing 32-value
    # converted-input block, without another conversion or scratch format.
    foreach(Q8EXT4_STORAGE RANGE 0 3)
        set(Q8EXT4_GEMM_STEM "q6_k_int8_input_gemm_s${Q8EXT4_STORAGE}")
        set(Q8EXT4_GEMM_SYMBOL "kQ8Ext4Q6_KGemmS${Q8EXT4_STORAGE}Spv")
        set(Q8EXT4_GEMM_HEADER
            "${VULKAN_SHADER_GEN_DIR}/${Q8EXT4_GEMM_STEM}.spv.hpp")
        embed_shader_variant(
            "src/libvulformer/shaders/packed_int8_input_gemm.comp"
            "${Q8EXT4_GEMM_SYMBOL}" "${Q8EXT4_GEMM_HEADER}"
            "-DVULFORMER_INPUT_STORAGE=0"
            "-DVULFORMER_OUTPUT_STORAGE=${Q8EXT4_STORAGE}"
            "-DQ8ACT_LOCAL_SIZE=32" "-DQ8ACT_COLUMN_TILE=2"
            "-DQ8ACT_ROW_TILE=8" "-DQ8ACT_WEIGHT_FORMAT=14")
        list(APPEND Q42_VULKAN_GEN_HEADERS "${Q8EXT4_GEMM_HEADER}")
        string(APPEND Q8ACT1_SHADER_INVENTORY
            "#include \"shaders/${Q8EXT4_GEMM_STEM}.spv.hpp\"\n")
        string(APPEND Q8EXT4_GEMM_SPANS
            "    std::span<const std::uint32_t>(${Q8EXT4_GEMM_SYMBOL}),\n")
    endforeach()
    string(APPEND Q8ACT1_SHADER_INVENTORY
        "inline const std::array<std::span<const std::uint32_t>, 4> kQ8Ext4Q6_KGemmModules{{\n${Q8EXT4_GEMM_SPANS}}};\n")
    # Q4_K uses the same converted-input tile with its own subblock
    # scale/minimum reconstruction and exact compiled module identity.
    foreach(Q8EXT5_STORAGE RANGE 0 3)
        set(Q8EXT5_GEMM_STEM "q4_k_int8_input_gemm_s${Q8EXT5_STORAGE}")
        set(Q8EXT5_GEMM_SYMBOL "kQ8Ext5Q4_KGemmS${Q8EXT5_STORAGE}Spv")
        set(Q8EXT5_GEMM_HEADER
            "${VULKAN_SHADER_GEN_DIR}/${Q8EXT5_GEMM_STEM}.spv.hpp")
        embed_shader_variant(
            "src/libvulformer/shaders/packed_int8_input_gemm.comp"
            "${Q8EXT5_GEMM_SYMBOL}" "${Q8EXT5_GEMM_HEADER}"
            "-DVULFORMER_INPUT_STORAGE=0"
            "-DVULFORMER_OUTPUT_STORAGE=${Q8EXT5_STORAGE}"
            "-DQ8ACT_LOCAL_SIZE=32" "-DQ8ACT_COLUMN_TILE=2"
            "-DQ8ACT_ROW_TILE=8" "-DQ8ACT_WEIGHT_FORMAT=12")
        list(APPEND Q42_VULKAN_GEN_HEADERS "${Q8EXT5_GEMM_HEADER}")
        string(APPEND Q8ACT1_SHADER_INVENTORY
            "#include \"shaders/${Q8EXT5_GEMM_STEM}.spv.hpp\"\n")
        string(APPEND Q8EXT5_GEMM_SPANS
            "    std::span<const std::uint32_t>(${Q8EXT5_GEMM_SYMBOL}),\n")
    endforeach()
    string(APPEND Q8ACT1_SHADER_INVENTORY
        "inline const std::array<std::span<const std::uint32_t>, 4> kQ8Ext5Q4_KGemmModules{{\n${Q8EXT5_GEMM_SPANS}}};\n")
    # Q5_K shares Q4_K's affine 32-weight subblocks, with an additional
    # fifth-bit plane and a distinct 176-byte physical block.
    foreach(Q8EXT7B_STORAGE RANGE 0 3)
        set(Q8EXT7B_GEMM_STEM "q5_k_int8_input_gemm_s${Q8EXT7B_STORAGE}")
        set(Q8EXT7B_GEMM_SYMBOL "kQ8Ext7BQ5_KGemmS${Q8EXT7B_STORAGE}Spv")
        set(Q8EXT7B_GEMM_HEADER
            "${VULKAN_SHADER_GEN_DIR}/${Q8EXT7B_GEMM_STEM}.spv.hpp")
        embed_shader_variant(
            "src/libvulformer/shaders/packed_int8_input_gemm.comp"
            "${Q8EXT7B_GEMM_SYMBOL}" "${Q8EXT7B_GEMM_HEADER}"
            "-DVULFORMER_INPUT_STORAGE=0"
            "-DVULFORMER_OUTPUT_STORAGE=${Q8EXT7B_STORAGE}"
            "-DQ8ACT_LOCAL_SIZE=32" "-DQ8ACT_COLUMN_TILE=2"
            "-DQ8ACT_ROW_TILE=8" "-DQ8ACT_WEIGHT_FORMAT=13")
        list(APPEND Q42_VULKAN_GEN_HEADERS "${Q8EXT7B_GEMM_HEADER}")
        string(APPEND Q8ACT1_SHADER_INVENTORY
            "#include \"shaders/${Q8EXT7B_GEMM_STEM}.spv.hpp\"\n")
        string(APPEND Q8EXT7B_GEMM_SPANS
            "    std::span<const std::uint32_t>(${Q8EXT7B_GEMM_SYMBOL}),\n")
    endforeach()
    string(APPEND Q8ACT1_SHADER_INVENTORY
        "inline const std::array<std::span<const std::uint32_t>, 4> kQ8Ext7BQ5_KGemmModules{{\n${Q8EXT7B_GEMM_SPANS}}};\n")
    foreach(Q3_K_INT8_STORAGE RANGE 0 3)
        set(Q3_K_INT8_GEMM_STEM "q3_k_int8_input_gemm_s${Q3_K_INT8_STORAGE}")
        set(Q3_K_INT8_GEMM_SYMBOL "kQ3_KInt8GemmS${Q3_K_INT8_STORAGE}Spv")
        set(Q3_K_INT8_GEMM_HEADER
            "${VULKAN_SHADER_GEN_DIR}/${Q3_K_INT8_GEMM_STEM}.spv.hpp")
        embed_shader_variant(
            "src/libvulformer/shaders/packed_int8_input_gemm.comp"
            "${Q3_K_INT8_GEMM_SYMBOL}" "${Q3_K_INT8_GEMM_HEADER}"
            "-DVULFORMER_INPUT_STORAGE=0"
            "-DVULFORMER_OUTPUT_STORAGE=${Q3_K_INT8_STORAGE}"
            "-DQ8ACT_LOCAL_SIZE=32" "-DQ8ACT_COLUMN_TILE=2"
            "-DQ8ACT_ROW_TILE=8" "-DQ8ACT_WEIGHT_FORMAT=11")
        list(APPEND Q42_VULKAN_GEN_HEADERS "${Q3_K_INT8_GEMM_HEADER}")
        string(APPEND Q8ACT1_SHADER_INVENTORY
            "#include \"shaders/${Q3_K_INT8_GEMM_STEM}.spv.hpp\"\n")
        string(APPEND Q3_K_INT8_GEMM_SPANS
            "    std::span<const std::uint32_t>(${Q3_K_INT8_GEMM_SYMBOL}),\n")
    endforeach()
    string(APPEND Q8ACT1_SHADER_INVENTORY
        "inline const std::array<std::span<const std::uint32_t>, 4> kQ3_KInt8GemmModules{{\n${Q3_K_INT8_GEMM_SPANS}}};\n")
    # MXFP4 retains its independent E2M1 block and E8M0 scale bindings while
    # sharing the converted-input tile, conversion scratch, and operation owner.
    foreach(Q8EXT6_STORAGE RANGE 0 3)
        set(Q8EXT6_GEMM_STEM "mxfp4_int8_input_gemm_s${Q8EXT6_STORAGE}")
        set(Q8EXT6_GEMM_SYMBOL "kQ8Ext6Mxfp4GemmS${Q8EXT6_STORAGE}Spv")
        set(Q8EXT6_GEMM_HEADER
            "${VULKAN_SHADER_GEN_DIR}/${Q8EXT6_GEMM_STEM}.spv.hpp")
        embed_shader_variant(
            "src/libvulformer/shaders/packed_int8_input_gemm.comp"
            "${Q8EXT6_GEMM_SYMBOL}" "${Q8EXT6_GEMM_HEADER}"
            "-DVULFORMER_INPUT_STORAGE=0"
            "-DVULFORMER_OUTPUT_STORAGE=${Q8EXT6_STORAGE}"
            "-DQ8ACT_LOCAL_SIZE=32" "-DQ8ACT_COLUMN_TILE=2"
            "-DQ8ACT_ROW_TILE=8" "-DQ8ACT_WEIGHT_FORMAT=39")
        list(APPEND Q42_VULKAN_GEN_HEADERS "${Q8EXT6_GEMM_HEADER}")
        string(APPEND Q8ACT1_SHADER_INVENTORY
            "#include \"shaders/${Q8EXT6_GEMM_STEM}.spv.hpp\"\n")
        string(APPEND Q8EXT6_GEMM_SPANS
            "    std::span<const std::uint32_t>(${Q8EXT6_GEMM_SYMBOL}),\n")
    endforeach()
    string(APPEND Q8ACT1_SHADER_INVENTORY
        "inline const std::array<std::span<const std::uint32_t>, 4> kQ8Ext6Mxfp4GemmModules{{\n${Q8EXT6_GEMM_SPANS}}};\n")
    foreach(PREFILL_FORMAT IN LISTS PACKED_PREFILL_FORMATS)
        packed_gemm_format_code("${PREFILL_FORMAT}" PREFILL_CODE)
        string(TOLOWER "${PREFILL_FORMAT}" PREFILL_STEM)
        if(PREFILL_FORMAT STREQUAL "Q6_K")
            set(PREFILL_MATRIX_SMALL_SHAPE "128;64;64")
        else()
            set(PREFILL_MATRIX_SMALL_SHAPE "128;128;32")
        endif()
        foreach(PREFILL_MATRIX_SHAPE IN ITEMS "${PREFILL_MATRIX_SMALL_SHAPE}" "256;128;32")
            list(GET PREFILL_MATRIX_SHAPE 0 PREFILL_MATRIX_ROWS)
            list(GET PREFILL_MATRIX_SHAPE 1 PREFILL_MATRIX_COLUMNS)
            list(GET PREFILL_MATRIX_SHAPE 2 PREFILL_MATRIX_DEPTH)
            set(PREFILL_MATRIX_STEM
                "${PREFILL_STEM}_prefill_matrix_fp32_${PREFILL_MATRIX_ROWS}")
            set(PREFILL_MATRIX_SYMBOL
                "k${PREFILL_FORMAT}PrefillMatrixFloat32Row${PREFILL_MATRIX_ROWS}Spv")
            set(PREFILL_MATRIX_HEADER "${VULKAN_SHADER_GEN_DIR}/${PREFILL_MATRIX_STEM}.spv.hpp")
            embed_shader_variant(
                "src/libvulformer/shaders/packed_k_prefill_matrix_fp32.comp"
                "${PREFILL_MATRIX_SYMBOL}" "${PREFILL_MATRIX_HEADER}"
                --target-env vulkan1.3
                "-DPACKED_WEIGHT_FORMAT=${PREFILL_CODE}"
                "-DTILE_ROWS=${PREFILL_MATRIX_ROWS}"
                "-DTILE_LANES=${PREFILL_MATRIX_ROWS}"
                "-DTILE_COLUMNS=${PREFILL_MATRIX_COLUMNS}"
                "-DTILE_DEPTH=${PREFILL_MATRIX_DEPTH}")
            list(APPEND Q42_VULKAN_GEN_HEADERS "${PREFILL_MATRIX_HEADER}")
            string(APPEND Q8ACT1_SHADER_INVENTORY
                "#include \"shaders/${PREFILL_MATRIX_STEM}.spv.hpp\"\n")
            string(APPEND PACKED_PREFILL_MODULE_CASES
                "  case VulkanKernelId::Quantized${PREFILL_FORMAT}PrefillMatrixRow${PREFILL_MATRIX_ROWS}: if (!output) return ${PREFILL_MATRIX_SYMBOL}; return {};\n")
        endforeach()
    endforeach()
    string(APPEND Q8ACT1_SHADER_INVENTORY
        "#include \"execution/vulkan_provider/vulkan_kernel_identity.hpp\"\n"
        "namespace vulformer {\n"
        "inline std::span<const std::uint32_t> packed_prefill_shader(VulkanKernelId id, std::size_t output) {\n"
        "  if (output >= 4) return {};\n"
        "  switch (id) {\n${PACKED_PREFILL_MODULE_CASES}  default: return {};\n  }\n}\n}\n")
    set(Q8ACT1_INVENTORY_HEADER
        "${VULKAN_SHADER_GEN_DIR}/q8act1_inventory.spv.hpp")
    file(GENERATE OUTPUT "${Q8ACT1_INVENTORY_HEADER}"
        CONTENT "${Q8ACT1_SHADER_INVENTORY}")
    list(APPEND Q42_VULKAN_GEN_HEADERS "${Q8ACT1_INVENTORY_HEADER}")

    # Reduced activation storage uses one checked dynamic-M shader per
    # representation and computation mode. The established Float32 exact-M
    # candidates remain unchanged and retain their tuned production identity.
    set(DTYPE4_QUANTIZED_SHADER_INVENTORY
        "#pragma once\n#include <array>\n#include <cstdint>\n#include <span>\n")
    foreach(DTYPE4_QUANTIZED_FORMAT IN ITEMS
            f16 q4_0 q5_0 q5_1 q8_0 q3_k q4_k q5_k q6_k mxfp4 iq4_nl iq4_xs)
        string(TOUPPER "${DTYPE4_QUANTIZED_FORMAT}"
            DTYPE4_QUANTIZED_FORMAT_UPPER)
        # Small Correctness cohorts need only four private accumulators.
        # Keep the same dynamic-M arithmetic and Float32 contract, with the
        # existing 32-row module for larger cohorts.
        set(DTYPE4_QUANTIZED_F32_CORRECTNESS_SPANS "")
        foreach(DTYPE4_CORRECTNESS_ROWS IN ITEMS 4 32)
            if(DTYPE4_CORRECTNESS_ROWS EQUAL 4)
                set(DTYPE4_CORRECTNESS_SUFFIX "_m4")
            else()
                set(DTYPE4_CORRECTNESS_SUFFIX "")
            endif()
            set(DTYPE4_QUANTIZED_F32_CORRECTNESS_STEM
                "dtype4_${DTYPE4_QUANTIZED_FORMAT}_uniform_c1_s0${DTYPE4_CORRECTNESS_SUFFIX}")
            set(DTYPE4_QUANTIZED_F32_CORRECTNESS_VAR
                "kDtype4${DTYPE4_QUANTIZED_FORMAT_UPPER}F32Correctness${DTYPE4_CORRECTNESS_SUFFIX}Spv")
            set(DTYPE4_QUANTIZED_F32_CORRECTNESS_HEADER
                "${VULKAN_SHADER_GEN_DIR}/${DTYPE4_QUANTIZED_F32_CORRECTNESS_STEM}.spv.hpp")
            embed_shader_variant(
                "src/libvulformer/shaders/${DTYPE4_QUANTIZED_FORMAT}_gemm.comp"
                "${DTYPE4_QUANTIZED_F32_CORRECTNESS_VAR}"
                "${DTYPE4_QUANTIZED_F32_CORRECTNESS_HEADER}"
                "-DACTIVE_M=${DTYPE4_CORRECTNESS_ROWS}"
                "-DVULFORMER_DYNAMIC_M=1"
                "-DVULFORMER_INPUT_STORAGE=0"
                "-DVULFORMER_OUTPUT_STORAGE=0"
                "-DVULFORMER_COMPUTATION_MODE=1")
            list(APPEND Q42_VULKAN_GEN_HEADERS
                "${DTYPE4_QUANTIZED_F32_CORRECTNESS_HEADER}")
            string(APPEND DTYPE4_QUANTIZED_SHADER_INVENTORY
                "#include \"shaders/${DTYPE4_QUANTIZED_F32_CORRECTNESS_STEM}.spv.hpp\"\n")
            string(APPEND DTYPE4_QUANTIZED_F32_CORRECTNESS_SPANS
                "    std::span<const std::uint32_t>(${DTYPE4_QUANTIZED_F32_CORRECTNESS_VAR}),\n")
        endforeach()
        string(APPEND DTYPE4_QUANTIZED_SHADER_INVENTORY
            "inline const std::array<std::span<const std::uint32_t>, 2> kDtype4${DTYPE4_QUANTIZED_FORMAT_UPPER}F32Correctness{{\n${DTYPE4_QUANTIZED_F32_CORRECTNESS_SPANS}}};\n")
        foreach(DTYPE4_QUANTIZED_DIRECTION IN ITEMS uniform to_f32 from_f32)
            set(DTYPE4_QUANTIZED_SPANS "")
            foreach(DTYPE4_COMPUTATION RANGE 0 1)
                foreach(DTYPE4_STORAGE RANGE 1 3)
                    if(DTYPE4_QUANTIZED_DIRECTION STREQUAL "uniform")
                        set(DTYPE4_QUANTIZED_INPUT ${DTYPE4_STORAGE})
                        set(DTYPE4_QUANTIZED_OUTPUT ${DTYPE4_STORAGE})
                    elseif(DTYPE4_QUANTIZED_DIRECTION STREQUAL "to_f32")
                        set(DTYPE4_QUANTIZED_INPUT ${DTYPE4_STORAGE})
                        set(DTYPE4_QUANTIZED_OUTPUT 0)
                    else()
                        set(DTYPE4_QUANTIZED_INPUT 0)
                        set(DTYPE4_QUANTIZED_OUTPUT ${DTYPE4_STORAGE})
                    endif()
                    set(DTYPE4_QUANTIZED_STEM
                        "dtype4_${DTYPE4_QUANTIZED_FORMAT}_${DTYPE4_QUANTIZED_DIRECTION}_c${DTYPE4_COMPUTATION}_s${DTYPE4_STORAGE}")
                    set(DTYPE4_QUANTIZED_VAR
                        "kDtype4${DTYPE4_QUANTIZED_FORMAT_UPPER}${DTYPE4_QUANTIZED_DIRECTION}C${DTYPE4_COMPUTATION}S${DTYPE4_STORAGE}Spv")
                    set(DTYPE4_QUANTIZED_HEADER
                        "${VULKAN_SHADER_GEN_DIR}/${DTYPE4_QUANTIZED_STEM}.spv.hpp")
                    embed_shader_variant(
                        "src/libvulformer/shaders/${DTYPE4_QUANTIZED_FORMAT}_gemm.comp"
                        "${DTYPE4_QUANTIZED_VAR}"
                        "${DTYPE4_QUANTIZED_HEADER}"
                        "-DACTIVE_M=32"
                        "-DVULFORMER_DYNAMIC_M=1"
                        "-DVULFORMER_INPUT_STORAGE=${DTYPE4_QUANTIZED_INPUT}"
                        "-DVULFORMER_OUTPUT_STORAGE=${DTYPE4_QUANTIZED_OUTPUT}"
                        "-DVULFORMER_COMPUTATION_MODE=${DTYPE4_COMPUTATION}")
                    list(APPEND Q42_VULKAN_GEN_HEADERS
                        "${DTYPE4_QUANTIZED_HEADER}")
                    string(APPEND DTYPE4_QUANTIZED_SHADER_INVENTORY
                        "#include \"shaders/${DTYPE4_QUANTIZED_STEM}.spv.hpp\"\n")
                    string(APPEND DTYPE4_QUANTIZED_SPANS
                        "    std::span<const std::uint32_t>(${DTYPE4_QUANTIZED_VAR}),\n")
                endforeach()
            endforeach()
            string(APPEND DTYPE4_QUANTIZED_SHADER_INVENTORY
                "inline const std::array<std::span<const std::uint32_t>, 6> kDtype4${DTYPE4_QUANTIZED_FORMAT_UPPER}${DTYPE4_QUANTIZED_DIRECTION}{{\n${DTYPE4_QUANTIZED_SPANS}}};\n")
        endforeach()
    endforeach()
    set(DTYPE4_QUANTIZED_SHADER_INVENTORY_HEADER
        "${VULKAN_SHADER_GEN_DIR}/dtype4_quantized_gemm_inventory.spv.hpp")
    file(GENERATE OUTPUT "${DTYPE4_QUANTIZED_SHADER_INVENTORY_HEADER}"
        CONTENT "${DTYPE4_QUANTIZED_SHADER_INVENTORY}")
    list(APPEND Q42_VULKAN_GEN_HEADERS
        "${DTYPE4_QUANTIZED_SHADER_INVENTORY_HEADER}")

    # A retained routed graph reserves a fixed physical M but reads the active
    # expert prefix from a device-produced count. These Float32 modules keep
    # that internal contract separate from ordinary exact-M selection.
    set(DEVICE_ACTIVE_QUANTIZED_SHADER_INVENTORY
        "#pragma once\n#include <array>\n#include <cstdint>\n#include <span>\n")
    foreach(DEVICE_ACTIVE_FORMAT IN ITEMS
            f16 q4_0 q5_0 q5_1 q8_0 q3_k q4_k q5_k q6_k mxfp4 iq4_nl iq4_xs)
        string(TOUPPER "${DEVICE_ACTIVE_FORMAT}" DEVICE_ACTIVE_FORMAT_UPPER)
        set(DEVICE_ACTIVE_FORMAT_SPANS "")
        foreach(DEVICE_ACTIVE_COMPUTATION RANGE 0 1)
            foreach(DEVICE_ACTIVE_BINDING RANGE 4 5)
                set(DEVICE_ACTIVE_STEM
                    "device_active_${DEVICE_ACTIVE_FORMAT}_c${DEVICE_ACTIVE_COMPUTATION}_b${DEVICE_ACTIVE_BINDING}")
                set(DEVICE_ACTIVE_VAR
                    "kDeviceActive${DEVICE_ACTIVE_FORMAT_UPPER}C${DEVICE_ACTIVE_COMPUTATION}B${DEVICE_ACTIVE_BINDING}Spv")
                set(DEVICE_ACTIVE_HEADER
                    "${VULKAN_SHADER_GEN_DIR}/${DEVICE_ACTIVE_STEM}.spv.hpp")
                embed_shader_variant(
                    "src/libvulformer/shaders/${DEVICE_ACTIVE_FORMAT}_gemm.comp"
                    "${DEVICE_ACTIVE_VAR}" "${DEVICE_ACTIVE_HEADER}"
                    "-DACTIVE_M=32"
                    "-DVULFORMER_DYNAMIC_M=1"
                    "-DVULFORMER_DEVICE_ACTIVE_ROWS=1"
                    "-DVULFORMER_DEVICE_ACTIVE_ROW_BINDING=${DEVICE_ACTIVE_BINDING}"
                    "-DVULFORMER_INPUT_STORAGE=0"
                    "-DVULFORMER_OUTPUT_STORAGE=0"
                    "-DVULFORMER_COMPUTATION_MODE=${DEVICE_ACTIVE_COMPUTATION}")
                list(APPEND Q42_VULKAN_GEN_HEADERS "${DEVICE_ACTIVE_HEADER}")
                string(APPEND DEVICE_ACTIVE_QUANTIZED_SHADER_INVENTORY
                    "#include \"shaders/${DEVICE_ACTIVE_STEM}.spv.hpp\"\n")
                string(APPEND DEVICE_ACTIVE_FORMAT_SPANS
                    "    std::span<const std::uint32_t>(${DEVICE_ACTIVE_VAR}),\n")
            endforeach()
        endforeach()
        string(APPEND DEVICE_ACTIVE_QUANTIZED_SHADER_INVENTORY
            "inline const std::array<std::span<const std::uint32_t>, 4> kDeviceActive${DEVICE_ACTIVE_FORMAT_UPPER}{{\n${DEVICE_ACTIVE_FORMAT_SPANS}}};\n")
    endforeach()
    set(DEVICE_ACTIVE_QUANTIZED_SHADER_INVENTORY_HEADER
        "${VULKAN_SHADER_GEN_DIR}/device_active_quantized_gemm_inventory.spv.hpp")
    file(GENERATE OUTPUT "${DEVICE_ACTIVE_QUANTIZED_SHADER_INVENTORY_HEADER}"
        CONTENT "${DEVICE_ACTIVE_QUANTIZED_SHADER_INVENTORY}")
    list(APPEND Q42_VULKAN_GEN_HEADERS
        "${DEVICE_ACTIVE_QUANTIZED_SHADER_INVENTORY_HEADER}")
    # A grouped expert dispatch uses one Y workgroup row per logical selected
    # choice and reads its expert-relative payload base from device metadata.
    # It recompiles the canonical per-format decoder rather than maintaining a
    # parallel grouped decoder implementation.
    set(GROUPED_EXPERT_QUANTIZED_SHADER_INVENTORY
        "#pragma once\n#include <array>\n#include <cstdint>\n#include <span>\n")
    foreach(GROUPED_EXPERT_FORMAT IN ITEMS
            f16 f32 bf16 q4_0 q5_0 q5_1 q8_0 q3_k q4_k q5_k q6_k mxfp4 iq4_nl iq4_xs)
        string(TOUPPER "${GROUPED_EXPERT_FORMAT}" GROUPED_EXPERT_FORMAT_UPPER)
        set(GROUPED_EXPERT_SOURCE
            "src/libvulformer/shaders/${GROUPED_EXPERT_FORMAT}_gemm.comp")
        set(GROUPED_EXPERT_SCALAR_FORMAT 1)
        if(GROUPED_EXPERT_FORMAT STREQUAL "f32")
            set(GROUPED_EXPERT_SOURCE "src/libvulformer/shaders/f16_gemm.comp")
            set(GROUPED_EXPERT_SCALAR_FORMAT 0)
        elseif(GROUPED_EXPERT_FORMAT STREQUAL "bf16")
            set(GROUPED_EXPERT_SOURCE "src/libvulformer/shaders/f16_gemm.comp")
            set(GROUPED_EXPERT_SCALAR_FORMAT 2)
        endif()
        if(GROUPED_EXPERT_FORMAT STREQUAL "mxfp4")
            set(GROUPED_EXPERT_ROUTE_BINDING 5)
            set(GROUPED_EXPERT_OFFSET_BINDING 6)
        else()
            set(GROUPED_EXPERT_ROUTE_BINDING 4)
            set(GROUPED_EXPERT_OFFSET_BINDING 5)
        endif()
        set(GROUPED_EXPERT_FIXED_SPANS "")
        # Only admitted pairs: F32 Performance/Correctness and selected
        # reduced Performance. Reuse each canonical format decoder.
        foreach(GROUPED_EXPERT_VARIANT RANGE 0 4)
            set(GROUPED_EXPERT_STORAGE 0)
            set(GROUPED_EXPERT_COMPUTATION 0)
            if(GROUPED_EXPERT_VARIANT EQUAL 1)
                set(GROUPED_EXPERT_COMPUTATION 1)
            elseif(GROUPED_EXPERT_VARIANT GREATER 1)
                math(EXPR GROUPED_EXPERT_STORAGE "${GROUPED_EXPERT_VARIANT} - 1")
            endif()
            set(GROUPED_EXPERT_STEM
                "grouped_expert_${GROUPED_EXPERT_FORMAT}_v${GROUPED_EXPERT_VARIANT}")
            set(GROUPED_EXPERT_VAR
                "kGroupedExpert${GROUPED_EXPERT_FORMAT_UPPER}V${GROUPED_EXPERT_VARIANT}Spv")
            set(GROUPED_EXPERT_FIXED_HEADER
                "${VULKAN_SHADER_GEN_DIR}/${GROUPED_EXPERT_STEM}_fixed.spv.hpp")
            embed_shader_variant(
                "${GROUPED_EXPERT_SOURCE}"
                "${GROUPED_EXPERT_VAR}Fixed" "${GROUPED_EXPERT_FIXED_HEADER}"
                "-DACTIVE_M=1"
                "-DVULFORMER_SCALAR_WEIGHT_FORMAT=${GROUPED_EXPERT_SCALAR_FORMAT}"
                "-DVULFORMER_GROUPED_EXPERT_ROWS=1"
                "-DVULFORMER_GROUPED_ROUTE_BINDING=${GROUPED_EXPERT_ROUTE_BINDING}"
                "-DVULFORMER_GROUPED_OFFSET_BINDING=${GROUPED_EXPERT_OFFSET_BINDING}"
                "-DVULFORMER_INPUT_STORAGE=${GROUPED_EXPERT_STORAGE}"
                "-DVULFORMER_OUTPUT_STORAGE=${GROUPED_EXPERT_STORAGE}"
                "-DVULFORMER_COMPUTATION_MODE=${GROUPED_EXPERT_COMPUTATION}"
                "-DVULFORMER_INVOCATION_OPERANDS=1"
                "-DVULFORMER_FIXED_STORAGE_PRIMARY=1"
                "-DVULFORMER_FIXED_GROUPED=1")
            list(APPEND Q42_VULKAN_GEN_HEADERS "${GROUPED_EXPERT_FIXED_HEADER}")
            string(APPEND GROUPED_EXPERT_QUANTIZED_SHADER_INVENTORY
                "#include \"shaders/${GROUPED_EXPERT_STEM}_fixed.spv.hpp\"\n")
            string(APPEND GROUPED_EXPERT_FIXED_SPANS
                "    std::span<const std::uint32_t>(${GROUPED_EXPERT_VAR}Fixed),\n")
        endforeach()
        string(APPEND GROUPED_EXPERT_QUANTIZED_SHADER_INVENTORY
            "inline const std::array<std::span<const std::uint32_t>, 5> kGroupedExpert${GROUPED_EXPERT_FORMAT_UPPER}Fixed{{\n${GROUPED_EXPERT_FIXED_SPANS}}};\n")
    endforeach()
    # Grouped rows extend the canonical INT16 consumer's address mapping.
    # Weight format specializes decoding; the K partition and reduction are
    # identical for every format and independent of model architecture.
    set(GROUPED_INT16_STEMS q5_0 ${KVR1_5_FORMAT_STEMS})
    set(GROUPED_INT16_SYMBOLS Q5_0 ${KVR1_5_FORMAT_SYMBOLS})
    set(GROUPED_INT16_CODES 6 ${KVR1_5_FORMAT_CODES})
    set(GROUPED_INT16_FIXED_MODULE_SPANS "")
    foreach(GROUPED_INT16_INDEX RANGE 0 8)
        list(GET GROUPED_INT16_STEMS ${GROUPED_INT16_INDEX} GROUPED_INT16_STEM)
        list(GET GROUPED_INT16_SYMBOLS ${GROUPED_INT16_INDEX} GROUPED_INT16_SYMBOL)
        list(GET GROUPED_INT16_CODES ${GROUPED_INT16_INDEX} GROUPED_INT16_CODE)
        if(GROUPED_INT16_STEM STREQUAL "mxfp4")
            set(GROUPED_INT16_ROUTE_BINDING 5)
            set(GROUPED_INT16_OFFSET_BINDING 6)
        else()
            set(GROUPED_INT16_ROUTE_BINDING 4)
            set(GROUPED_INT16_OFFSET_BINDING 5)
        endif()
        set(GROUPED_INT16_FIXED_HEADER
            "${VULKAN_SHADER_GEN_DIR}/grouped_expert_int16_${GROUPED_INT16_STEM}_fixed.spv.hpp")
        embed_shader_variant(
            "src/libvulformer/shaders/packed_int8_input_gemm.comp"
            "kGroupedExpertInt16${GROUPED_INT16_SYMBOL}SpvFixed" "${GROUPED_INT16_FIXED_HEADER}"
            "-DVULFORMER_INPUT_STORAGE=0" "-DVULFORMER_OUTPUT_STORAGE=0"
            "-DVULFORMER_COMPUTATION_MODE=0"
            "-DQ8ACT_LOCAL_SIZE=32" "-DQ8ACT_COLUMN_TILE=2"
            "-DQ8ACT_ROW_TILE=1" "-DQ8ACT_WEIGHT_FORMAT=${GROUPED_INT16_CODE}"
            "-DQ8ACT_INPUT_COMPONENTS=2"
            "-DVULFORMER_GROUPED_EXPERT_ROWS=1"
            "-DVULFORMER_GROUPED_ROUTE_BINDING=${GROUPED_INT16_ROUTE_BINDING}"
            "-DVULFORMER_GROUPED_OFFSET_BINDING=${GROUPED_INT16_OFFSET_BINDING}"
            "-DVULFORMER_INVOCATION_OPERANDS=1"
            "-DVULFORMER_FIXED_STORAGE_PRIMARY=1"
            "-DVULFORMER_FIXED_GROUPED=1")
        list(APPEND Q42_VULKAN_GEN_HEADERS "${GROUPED_INT16_FIXED_HEADER}")
        string(APPEND GROUPED_EXPERT_QUANTIZED_SHADER_INVENTORY
            "#include \"shaders/grouped_expert_int16_${GROUPED_INT16_STEM}_fixed.spv.hpp\"\n")
        string(APPEND GROUPED_INT16_FIXED_MODULE_SPANS
            "    std::span<const std::uint32_t>(kGroupedExpertInt16${GROUPED_INT16_SYMBOL}SpvFixed),\n")
        math(EXPR GROUPED_INT16_MAP_BINDING "${GROUPED_INT16_OFFSET_BINDING} + 1")
        set(GROUPED_INT16_ROW8_FIXED_HEADER
            "${VULKAN_SHADER_GEN_DIR}/grouped_expert_int16_row8_${GROUPED_INT16_STEM}_fixed.spv.hpp")
        embed_shader_variant(
            "src/libvulformer/shaders/packed_int8_input_gemm.comp"
            "kGroupedExpertInt16Row8${GROUPED_INT16_SYMBOL}SpvFixed" "${GROUPED_INT16_ROW8_FIXED_HEADER}"
            "-DVULFORMER_INPUT_STORAGE=0" "-DVULFORMER_OUTPUT_STORAGE=0"
            "-DVULFORMER_COMPUTATION_MODE=0"
            "-DQ8ACT_LOCAL_SIZE=32" "-DQ8ACT_COLUMN_TILE=2"
            "-DQ8ACT_ROW_TILE=8" "-DQ8ACT_WEIGHT_FORMAT=${GROUPED_INT16_CODE}"
            "-DQ8ACT_INPUT_COMPONENTS=2"
            "-DVULFORMER_GROUPED_EXPERT_ROWS=1"
            "-DVULFORMER_GROUPED_ROUTE_BINDING=${GROUPED_INT16_ROUTE_BINDING}"
            "-DVULFORMER_GROUPED_OFFSET_BINDING=${GROUPED_INT16_OFFSET_BINDING}"
            "-DVULFORMER_GROUPED_MAP_BINDING=${GROUPED_INT16_MAP_BINDING}"
            "-DVULFORMER_INVOCATION_OPERANDS=1"
            "-DVULFORMER_FIXED_STORAGE_PRIMARY=1"
            "-DVULFORMER_FIXED_GROUPED=1")
        list(APPEND Q42_VULKAN_GEN_HEADERS "${GROUPED_INT16_ROW8_FIXED_HEADER}")
        string(APPEND GROUPED_EXPERT_QUANTIZED_SHADER_INVENTORY
            "#include \"shaders/grouped_expert_int16_row8_${GROUPED_INT16_STEM}_fixed.spv.hpp\"\n")
        string(APPEND GROUPED_INT16_FIXED_MODULE_SPANS
            "    std::span<const std::uint32_t>(kGroupedExpertInt16Row8${GROUPED_INT16_SYMBOL}SpvFixed),\n")
        set(GROUPED_INT16_SHUFFLE_FIXED_HEADER
            "${VULKAN_SHADER_GEN_DIR}/grouped_expert_int16_row8_shuffle_${GROUPED_INT16_STEM}_fixed.spv.hpp")
        embed_shader_variant(
            "src/libvulformer/shaders/packed_int8_input_gemm.comp"
            "kGroupedExpertInt16Row8Shuffle${GROUPED_INT16_SYMBOL}SpvFixed"
            "${GROUPED_INT16_SHUFFLE_FIXED_HEADER}"
            --target-env vulkan1.1
            "-DVULFORMER_INPUT_STORAGE=0" "-DVULFORMER_OUTPUT_STORAGE=0"
            "-DVULFORMER_COMPUTATION_MODE=0"
            "-DQ8ACT_LOCAL_SIZE=32" "-DQ8ACT_COLUMN_TILE=2"
            "-DQ8ACT_ROW_TILE=8" "-DQ8ACT_WEIGHT_FORMAT=${GROUPED_INT16_CODE}"
            "-DQ8ACT_INPUT_COMPONENTS=2" "-DVULFORMER_DOT_SUBGROUP32=1"
            "-DVULFORMER_GROUPED_EXPERT_ROWS=1"
            "-DVULFORMER_GROUPED_ROUTE_BINDING=${GROUPED_INT16_ROUTE_BINDING}"
            "-DVULFORMER_GROUPED_OFFSET_BINDING=${GROUPED_INT16_OFFSET_BINDING}"
            "-DVULFORMER_GROUPED_MAP_BINDING=${GROUPED_INT16_MAP_BINDING}"
            "-DVULFORMER_INVOCATION_OPERANDS=1"
            "-DVULFORMER_FIXED_STORAGE_PRIMARY=1"
            "-DVULFORMER_FIXED_GROUPED=1")
        list(APPEND Q42_VULKAN_GEN_HEADERS "${GROUPED_INT16_SHUFFLE_FIXED_HEADER}")
        string(APPEND GROUPED_EXPERT_QUANTIZED_SHADER_INVENTORY
            "#include \"shaders/grouped_expert_int16_row8_shuffle_${GROUPED_INT16_STEM}_fixed.spv.hpp\"\n")
        string(APPEND GROUPED_INT16_FIXED_MODULE_SPANS
            "    std::span<const std::uint32_t>(kGroupedExpertInt16Row8Shuffle${GROUPED_INT16_SYMBOL}SpvFixed),\n")
    endforeach()
    string(APPEND GROUPED_EXPERT_QUANTIZED_SHADER_INVENTORY
        "inline const auto kGroupedExpertInt16FixedModules = std::array{\n${GROUPED_INT16_FIXED_MODULE_SPANS}};\n")
    set(EXPERT_ROW_MAP_HEADER "${VULKAN_SHADER_GEN_DIR}/expert_row_map.spv.hpp")
    embed_shader("src/libvulformer/shaders/expert_row_map.comp"
        "kExpertRowMapSpv" "${EXPERT_ROW_MAP_HEADER}")
    list(APPEND Q42_VULKAN_GEN_HEADERS "${EXPERT_ROW_MAP_HEADER}")
    set(EXPERT_ROW_MAP_FIXED_HEADER
        "${VULKAN_SHADER_GEN_DIR}/expert_row_map_fixed.spv.hpp")
    embed_shader_variant("src/libvulformer/shaders/expert_row_map.comp"
        "kExpertRowMapFixedSpv" "${EXPERT_ROW_MAP_FIXED_HEADER}"
        "-DVULFORMER_FIXED_STORAGE_PRIMARY=1")
    list(APPEND Q42_VULKAN_GEN_HEADERS "${EXPERT_ROW_MAP_FIXED_HEADER}")
    set(GROUPED_EXPERT_QUANTIZED_SHADER_INVENTORY_HEADER
        "${VULKAN_SHADER_GEN_DIR}/grouped_expert_quantized_gemm_inventory.spv.hpp")
    file(GENERATE OUTPUT "${GROUPED_EXPERT_QUANTIZED_SHADER_INVENTORY_HEADER}"
        CONTENT "${GROUPED_EXPERT_QUANTIZED_SHADER_INVENTORY}")
    list(APPEND Q42_VULKAN_GEN_HEADERS
        "${GROUPED_EXPERT_QUANTIZED_SHADER_INVENTORY_HEADER}")
    # The palette's production GEMM variants must be present before the
    # projection argument inventory is frozen below. Otherwise admission of
    # low-bit GGUF models cannot find the paired invocation module.
    foreach(PALETTE_ROWS IN ITEMS 4 32)
        foreach(PALETTE_MODE IN ITEMS 0 1)
            set(PALETTE_GEMM_HEADER
                "${VULKAN_SHADER_GEN_DIR}/four_bit_palette_m${PALETTE_ROWS}_c${PALETTE_MODE}.spv.hpp")
            embed_shader_variant(
                "src/libvulformer/shaders/four_bit_palette_gemm.comp"
                "kFourBitPaletteM${PALETTE_ROWS}C${PALETTE_MODE}Spv"
                "${PALETTE_GEMM_HEADER}"
                "-DACTIVE_M=${PALETTE_ROWS}"
                "-DVULFORMER_INPUT_STORAGE=0"
                "-DVULFORMER_OUTPUT_STORAGE=0"
                "-DVULFORMER_COMPUTATION_MODE=${PALETTE_MODE}")
            list(APPEND VULKAN_GEN_HEADERS "${PALETTE_GEMM_HEADER}")
        endforeach()
    endforeach()
    get_property(PROJECTION_ARGUMENT_HEADERS GLOBAL
        PROPERTY VULFORMER_PROJECTION_ARGUMENT_HEADERS)
    get_property(PROJECTION_ARGUMENT_RECIPES GLOBAL
        PROPERTY VULFORMER_PROJECTION_ARGUMENT_RECIPES)
    set(PROJECTION_ARGUMENT_INVENTORY
        "#pragma once\n#include <array>\n#include <span>\n#include <cstdint>\n")
    set(PROJECTION_ARGUMENT_ENTRIES "")
    foreach(PROJECTION_RECIPE IN LISTS PROJECTION_ARGUMENT_RECIPES)
        string(REPLACE "|" ";" PROJECTION_FIELDS "${PROJECTION_RECIPE}")
        list(GET PROJECTION_FIELDS 0 PROJECTION_NATIVE_SYMBOL)
        list(GET PROJECTION_FIELDS 1 PROJECTION_FIXED_SYMBOL)
        list(GET PROJECTION_FIELDS 2 PROJECTION_NATIVE_HEADER)
        list(GET PROJECTION_FIELDS 3 PROJECTION_FIXED_HEADER)
        list(GET PROJECTION_FIELDS 4 PROJECTION_ARGUMENT_BINDING)
        get_filename_component(PROJECTION_NATIVE_HEADER "${PROJECTION_NATIVE_HEADER}" NAME)
        get_filename_component(PROJECTION_FIXED_HEADER "${PROJECTION_FIXED_HEADER}" NAME)
        string(APPEND PROJECTION_ARGUMENT_INVENTORY
            "#include \"shaders/${PROJECTION_NATIVE_HEADER}\"\n#include \"shaders/${PROJECTION_FIXED_HEADER}\"\n")
        string(APPEND PROJECTION_ARGUMENT_ENTRIES
            "    QuantizedProjectionArgumentShader{${PROJECTION_NATIVE_SYMBOL}, ${PROJECTION_FIXED_SYMBOL}, ${PROJECTION_ARGUMENT_BINDING}},\n")
    endforeach()
    string(APPEND PROJECTION_ARGUMENT_INVENTORY
        "struct QuantizedProjectionArgumentShader final {\n    const std::span<const std::uint32_t> native, fixed;\n    const std::size_t argument_binding;\n};\ninline const auto kQuantizedProjectionArgumentShaders = std::array{\n${PROJECTION_ARGUMENT_ENTRIES}};\n")
    set(PROJECTION_ARGUMENT_INVENTORY_HEADER
        "${VULKAN_SHADER_GEN_DIR}/quantized_projection_argument_inventory.spv.hpp")
    file(GENERATE OUTPUT "${PROJECTION_ARGUMENT_INVENTORY_HEADER}"
        CONTENT "${PROJECTION_ARGUMENT_INVENTORY}")
    list(APPEND Q42_VULKAN_GEN_HEADERS ${PROJECTION_ARGUMENT_HEADERS}
        "${PROJECTION_ARGUMENT_INVENTORY_HEADER}")
    set(VULKAN_GEN_HEADER "${VULKAN_SHADER_GEN_DIR}/prepared_gemm_fp32.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS ${VULKAN_GEN_HEADER})
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/elementwise_mul_fp32.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/elementwise_silu_mul_fp32.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/elementwise_gelu_mul_fp32.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/elementwise_unary_fp32.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/argmax_fixed_direct_fp32.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/argmax_finite_direct.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/bf16_wide_rows_gemm.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/argmax_fixed_fp32.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/argmax_sampling_direct.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/argmax_sampling.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS
        "${VULKAN_SHADER_GEN_DIR}/integer_sampling_nucleus_direct.spv.hpp"
        "${VULKAN_SHADER_GEN_DIR}/integer_sampling_nucleus.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/integer_sampling_cdf_direct.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/integer_sampling_cdf.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/parallel_residual_fp32.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS
        "${VULKAN_SHADER_GEN_DIR}/qwen4_sparse_attention_summary.spv.hpp"
        "${VULKAN_SHADER_GEN_DIR}/qwen4_sparse_attention_reduce.spv.hpp"
        "${VULKAN_SHADER_GEN_DIR}/qwen4_indexer_norm_rope.spv.hpp")
    foreach(QWEN4_INDEXER_STAGE RANGE 0 2)
        list(APPEND VULKAN_GEN_HEADERS
            "${VULKAN_SHADER_GEN_DIR}/qwen4_sparse_indexer_${QWEN4_INDEXER_STAGE}.spv.hpp")
    endforeach()
    foreach(GATED_DELTA_OPERATION IN ITEMS gates conv1d rule)
        list(APPEND VULKAN_GEN_HEADERS
            "${VULKAN_SHADER_GEN_DIR}/gated_delta_${GATED_DELTA_OPERATION}_fp32.spv.hpp")
    endforeach()
    foreach(SAMPLING_RADIX_PHASE RANGE 0 2)
        list(APPEND VULKAN_GEN_HEADERS
            "${VULKAN_SHADER_GEN_DIR}/integer_sampling_radix_${SAMPLING_RADIX_PHASE}_direct.spv.hpp"
            "${VULKAN_SHADER_GEN_DIR}/integer_sampling_radix_${SAMPLING_RADIX_PHASE}.spv.hpp")
    endforeach()
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/integer_sampling_mass_direct.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/integer_sampling_mass.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/rowsigmoidmultiply_fixed_fp32.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/rowsigmoidmultiply_fixed_correctness_fp32.spv.hpp")
    foreach(DMC_SCALAR_EMBEDDING IN ITEMS fp32 bf16)
        foreach(DMC_EMBEDDING_ADDRESS IN ITEMS bank direct)
            list(APPEND VULKAN_GEN_HEADERS
                "${VULKAN_SHADER_GEN_DIR}/token_embedding_${DMC_SCALAR_EMBEDDING}_fixed_${DMC_EMBEDDING_ADDRESS}_fp32.spv.hpp"
                "${VULKAN_SHADER_GEN_DIR}/token_embedding_${DMC_SCALAR_EMBEDDING}_fixed_${DMC_EMBEDDING_ADDRESS}_correctness_fp32.spv.hpp"
                "${VULKAN_SHADER_GEN_DIR}/token_embedding_${DMC_SCALAR_EMBEDDING}_fixed_${DMC_EMBEDDING_ADDRESS}_f16.spv.hpp"
                "${VULKAN_SHADER_GEN_DIR}/token_embedding_${DMC_SCALAR_EMBEDDING}_fixed_${DMC_EMBEDDING_ADDRESS}_bf16.spv.hpp")
        endforeach()
    endforeach()
    foreach(KV_CANDIDATE_STORAGE RANGE 1 3)
        list(APPEND VULKAN_GEN_HEADERS
            "${VULKAN_SHADER_GEN_DIR}/kv_candidate_unary_${KV_CANDIDATE_STORAGE}.spv.hpp")
    endforeach()
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/paged_kv_encode_block_fixed.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/paged_kv_encode_block_arguments.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/m19_2_paged_attention_summary_fp32.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/paged_attention_fused_fp32.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/paged_attention_decode_block_fp32.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/paged_attention_decode_block_fixed_fp32.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/paged_attention_reduce_fixed_fp32.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/paged_attention_decode_cohort_fp32.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/paged_attention_decode_cohort_fixed_fp32.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_correctness_fp32.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_fixed_correctness_fp32.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_fixed_fp32.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_prefill_tiled_fp32.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_prefill_matrix_fp32.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_write_fixed_fp32.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_encoded_correctness_fp32.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_fixed_encoded_correctness_fp32.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_encoded_fp32.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_fixed_encoded_fp32.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_split_fp32.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_fixed_split_fp32.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_encoded_split_fp32.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_fixed_encoded_split_fp32.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_split_reduce.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_fixed_split_reduce.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_encoded_q10_fp32.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_fixed_encoded_q10_fp32.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_encoded_q8_intdot.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_fixed_encoded_q8_intdot.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_encoded_q10_intdot.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_fixed_encoded_q10_intdot.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_fixed_encoded_q8_intdot_generic_split.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_fixed_encoded_q10_intdot_generic_split.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS
        "${VULKAN_SHADER_GEN_DIR}/gemma4_mtp_committed_q10.spv.hpp"
        "${VULKAN_SHADER_GEN_DIR}/gemma4_mtp_committed_q10_split.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_q8_intdot_split.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_fixed_q8_intdot_split.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_q10_intdot_split.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_fixed_q10_intdot_split.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_q8_scalar_tile.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_fixed_q8_scalar_tile.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_llama_q8.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_fixed_llama_q8.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_llama_q10.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_fixed_llama_q10.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_nv2_q10.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_fixed_nv2_q10.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_nv2_q8.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_nv2_q8_split.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_nv2_q8_split256.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_fixed_nv2_q8_split256.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_nv2_q8_long256.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_cohort_fixed_nv2_q8_long256.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/paged_attention_nv2_q8_split_reduce.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/paged_attention_fixed_nv2_q8_split_reduce.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_write_encoded_fp32.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/paged_attention_compiled_decode_write_fixed_encoded_fp32.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/compact_mla_attention_sealed_summary_fp32.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/m19_2_paged_attention_reduce_fp32.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/m19_rmsnorm_fp32.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/m19_residual_add_fp32.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/m19_residual_rmsnorm_fixed_fp32.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/silu_int16_input_convert_fixed.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/compact_mla_query_rope_fp32.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/m19_token_embedding_gather_fp32.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/m19_token_embedding_gather_bf16.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/a4_2_gpt_oss_swiglu_fp32.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/f16_embedding_gather.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/q4_0_embedding_gather.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/q5_1_embedding_gather.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/q8_0_embedding_gather.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/q5_0_embedding_gather.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/q4_k_embedding_gather.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/q5_k_embedding_gather.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/q3_k_embedding_gather.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/iq4_nl_embedding_gather.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/iq4_xs_embedding_gather.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS "${VULKAN_SHADER_GEN_DIR}/q6_k_embedding_gather.spv.hpp")
    list(APPEND VULKAN_GEN_HEADERS ${DTYPE4_VULKAN_GEN_HEADERS})
    set(FOUR_BIT_PALETTE_GEMM_HEADER
        "${VULKAN_SHADER_GEN_DIR}/four_bit_palette_gemm.spv.hpp")
    embed_shader_variant(
        "src/libvulformer/shaders/four_bit_palette_gemm.comp"
        "kFourBitPaletteGemmSpv" "${FOUR_BIT_PALETTE_GEMM_HEADER}"
        "-DACTIVE_M=4" "-DVULFORMER_INPUT_STORAGE=0"
        "-DVULFORMER_OUTPUT_STORAGE=0" "-DVULFORMER_COMPUTATION_MODE=1")
    set(FOUR_BIT_PALETTE_GATHER_HEADER
        "${VULKAN_SHADER_GEN_DIR}/four_bit_palette_embedding_gather.spv.hpp")
    embed_shader_variant(
        "src/libvulformer/shaders/four_bit_palette_embedding_gather.comp"
        "kFourBitPaletteEmbeddingGatherSpv"
        "${FOUR_BIT_PALETTE_GATHER_HEADER}"
        "-DVULFORMER_INPUT_STORAGE=0" "-DVULFORMER_OUTPUT_STORAGE=0"
        "-DVULFORMER_COMPUTATION_MODE=1")
    list(APPEND VULKAN_GEN_HEADERS
        "${FOUR_BIT_PALETTE_GEMM_HEADER}"
        "${FOUR_BIT_PALETTE_GATHER_HEADER}")
    foreach(PALETTE_MODE IN ITEMS 0 1)
        set(PALETTE_GATHER_HEADER
            "${VULKAN_SHADER_GEN_DIR}/four_bit_palette_gather_c${PALETTE_MODE}.spv.hpp")
        embed_shader_variant(
            "src/libvulformer/shaders/four_bit_palette_embedding_gather.comp"
            "kFourBitPaletteGatherC${PALETTE_MODE}Spv"
            "${PALETTE_GATHER_HEADER}"
            "-DVULFORMER_INPUT_STORAGE=0" "-DVULFORMER_OUTPUT_STORAGE=0"
            "-DVULFORMER_COMPUTATION_MODE=${PALETTE_MODE}")
        list(APPEND VULKAN_GEN_HEADERS "${PALETTE_GATHER_HEADER}")
        set(PALETTE_GATHER_INVOCATION_HEADER
            "${VULKAN_SHADER_GEN_DIR}/four_bit_palette_gather_invocation_c${PALETTE_MODE}.spv.hpp")
        embed_shader_variant(
            "src/libvulformer/shaders/four_bit_palette_embedding_gather.comp"
            "kFourBitPaletteGatherInvocationC${PALETTE_MODE}Spv"
            "${PALETTE_GATHER_INVOCATION_HEADER}"
            "-DVULFORMER_INPUT_STORAGE=0" "-DVULFORMER_OUTPUT_STORAGE=0"
            "-DVULFORMER_COMPUTATION_MODE=${PALETTE_MODE}"
            "-DVULFORMER_INVOCATION_OPERANDS=1")
        list(APPEND VULKAN_GEN_HEADERS "${PALETTE_GATHER_INVOCATION_HEADER}")
        set(PALETTE_GROUPED_FIXED_HEADER
            "${VULKAN_SHADER_GEN_DIR}/four_bit_palette_grouped_c${PALETTE_MODE}_fixed.spv.hpp")
        embed_shader_variant(
            "src/libvulformer/shaders/four_bit_palette_gemm.comp"
            "kFourBitPaletteGroupedC${PALETTE_MODE}SpvFixed"
            "${PALETTE_GROUPED_FIXED_HEADER}"
            "-DACTIVE_M=1" "-DVULFORMER_GROUPED_EXPERT_ROWS=1"
            "-DVULFORMER_GROUPED_ROUTE_BINDING=4"
            "-DVULFORMER_GROUPED_OFFSET_BINDING=5"
            "-DVULFORMER_INPUT_STORAGE=0" "-DVULFORMER_OUTPUT_STORAGE=0"
            "-DVULFORMER_COMPUTATION_MODE=${PALETTE_MODE}"
            "-DVULFORMER_INVOCATION_OPERANDS=1"
            "-DVULFORMER_FIXED_STORAGE_PRIMARY=1"
            "-DVULFORMER_FIXED_GROUPED=1")
        list(APPEND VULKAN_GEN_HEADERS "${PALETTE_GROUPED_FIXED_HEADER}")
    endforeach()
    add_custom_target(vulformer_vulkan_shaders DEPENDS ${VULKAN_GEN_HEADERS})
    add_custom_target(vulformer_quantized_vulkan_shaders
        DEPENDS ${Q42_VULKAN_GEN_HEADERS})
endif()

# Shared source lists
set(LIB_CORE
    src/libvulformer/application_runtime_root.cpp
    src/libvulformer/model/model_sampling_defaults.cpp
    src/libvulformer/model/qwen3_relevance_profile.cpp
    src/libvulformer/native_model_service.cpp
    src/libvulformer/output_constraint_registry.cpp
    src/libvulformer/output_constraint_tokens.cpp
    src/libvulformer/output_constraint_runtime.cpp
    src/libvulformer/output_constraint_choice.cpp
    src/libvulformer/output_constraint_syntax.cpp
    src/libvulformer/output_constraint_incremental.cpp
    src/libvulformer/output_constraint_schema.cpp
    src/libvulformer/output_constraint_language.cpp
    src/libvulformer/chat_tool_profile.cpp
    src/libvulformer/templarity_chat_host.cpp
    src/libvulformer/karpathy_tokenizer.cpp
    src/libvulformer/model_utils.cpp
    src/libvulformer/layer_program.cpp
    src/libvulformer/transfer.cpp
    src/libvulformer/task_graph.cpp
    src/libvulformer/task_graph_scheduler.cpp
    src/libvulformer/cpu_task_nodes.cpp
    src/libvulformer/prepared_gemm_task_nodes.cpp
    src/libvulformer/prepared_gemm_resident_task_nodes.cpp
    src/libvulformer/scratch_buffer.cpp
    src/libvulformer/ffn_activation_plan.cpp
    src/libvulformer/resident_elementwise.cpp
    src/libvulformer/resident_elementwise_task_nodes.cpp
    src/libvulformer/resident_elementwise_silu_mul_task_node.cpp
    src/libvulformer/resident_ffn_lowering.cpp
    src/libvulformer/tensor_slice_lowering.cpp
    src/libvulformer/tensor_arena.cpp
    src/libvulformer/distributed_runtime.cpp
    src/libvulformer/request_runtime.cpp
    src/libvulformer/kv/kv_reservation.cpp
    src/libvulformer/kv/kv_layer_placement_plan.cpp
    src/libvulformer/execution/placement/local_device_inventory.cpp
    src/libvulformer/execution/placement/local_fixed_weight_assignment.cpp
    src/libvulformer/execution/placement/fixed_weight_placement_plan.cpp
    src/libvulformer/execution/placement/fixed_weight_gguf_inventory.cpp
    src/libvulformer/execution/placement/fixed_weight_hf_inventory.cpp
    src/libvulformer/kv/kv_page_storage.cpp
    src/libvulformer/kv/kv_block_codec.cpp
    src/libvulformer/kv/cpu_kv_range_storage.cpp
    src/libvulformer/kv/cpu_kv_page_manager.cpp
    src/libvulformer/kv/cpu_layered_kv_page_manager.cpp
    src/libvulformer/kv/request_paged_kv_state.cpp
    src/libvulformer/kv/cpu_kv_page_writer.cpp
)

if(VULFORMER_ENABLE_VULKAN)
    list(APPEND LIB_CORE
        src/libvulformer/vulkan_transfer_task_nodes.cpp
    )
endif()

set(LIB_CAPI
    src/libvulformer/vulformer.cpp
)

add_subdirectory(src/libvulformer/core/checked)
add_subdirectory(src/libvulformer/core/bytes)
add_subdirectory(src/libvulformer/io/file)
add_subdirectory(src/libvulformer/io/process)
add_subdirectory(src/libvulformer/core/digest)
add_subdirectory(src/libvulformer/core/identity)
add_subdirectory(src/libvulformer/text/utf8)
add_subdirectory(src/libvulformer/core/json)
add_subdirectory(src/libvulformer/tokenizer/common)
add_subdirectory(src/libvulformer/format/gguf)

add_subdirectory(src/libvulformer/format/safetensors)
add_subdirectory(src/libvulformer/representation/mxfp4)
add_subdirectory(src/libvulformer/representation/four_bit_import)
add_subdirectory(src/libvulformer/model/rotary)
add_subdirectory(src/libvulformer/model/hf)
add_subdirectory(src/libvulformer/model/gpt_oss)
add_subdirectory(src/libvulformer/model/gguf)

# Canonical lower owner for the root placement and tensor value/storage
# implementation. Final archives and private direct-test companions reuse
# these objects; no first-party source is compiled by a second target.
add_library(vulformer_tensor_objects OBJECT
    src/libvulformer/place.cpp
    src/libvulformer/tensor_handle.cpp
    src/libvulformer/tensor_arena_layout.cpp)
set_target_properties(vulformer_tensor_objects PROPERTIES
    POSITION_INDEPENDENT_CODE ON)
target_include_directories(vulformer_tensor_objects PRIVATE
    src/libvulformer)
target_link_libraries(vulformer_tensor_objects PRIVATE vulformer_bytes vulformer_checked)
if(VULFORMER_ENABLE_VULKAN)
    target_compile_definitions(
        vulformer_tensor_objects PRIVATE VULFORMER_ENABLE_VULKAN)
    target_include_directories(vulformer_tensor_objects PRIVATE
        ${CMAKE_CURRENT_BINARY_DIR}/gen_include
        ${Vulkan_INCLUDE_DIRS})
    target_link_libraries(vulformer_tensor_objects PRIVATE Vulkan::Vulkan)
endif()

add_library(vulformer_tensor STATIC
    $<TARGET_OBJECTS:vulformer_tensor_objects>)
target_include_directories(vulformer_tensor PUBLIC
    src/libvulformer)
target_link_libraries(vulformer_tensor PRIVATE vulformer_bytes vulformer_checked)

# Canonical lower owner for the generic prepared-GEMM abstraction. Keeping it
# outside the root core object set lets lower module companions remain
# link-closed without recompiling the implementation or linking a mega-target.
add_library(vulformer_gemm_backend_objects OBJECT
    src/libvulformer/gemm_backend.cpp)
set_target_properties(vulformer_gemm_backend_objects PROPERTIES
    POSITION_INDEPENDENT_CODE ON)
target_include_directories(vulformer_gemm_backend_objects PRIVATE
    src/libvulformer)
if(VULFORMER_ENABLE_VULKAN)
    target_compile_definitions(vulformer_gemm_backend_objects PRIVATE
        VULFORMER_ENABLE_VULKAN)
    target_include_directories(vulformer_gemm_backend_objects PRIVATE
        ${Vulkan_INCLUDE_DIRS})
endif()
add_library(vulformer_gemm_backend STATIC
    $<TARGET_OBJECTS:vulformer_gemm_backend_objects>)
target_include_directories(vulformer_gemm_backend PUBLIC
    src/libvulformer)
target_link_libraries(vulformer_gemm_backend PRIVATE vulformer_tensor)
if(VULFORMER_ENABLE_VULKAN)
    target_link_libraries(vulformer_gemm_backend PRIVATE Vulkan::Vulkan)
endif()

add_subdirectory(src/libvulformer/execution/diagnostic_timing)
add_subdirectory(src/libvulformer/execution/protocol)
add_subdirectory(src/libvulformer/execution/restricted_coroutine)
add_subdirectory(src/libvulformer/execution/request_progression)
add_subdirectory(src/libvulformer/execution/architecture_semantics)
add_subdirectory(src/libvulformer/execution/physical_operation)
add_subdirectory(src/libvulformer/execution/cpu_provider)
add_subdirectory(src/libvulformer/execution/vulkan_provider)
add_subdirectory(src/libvulformer/scheduler)
add_subdirectory(src/libvulformer/execution/service_runtime)
add_subdirectory(src/libvulformer/execution/model_instance)
add_subdirectory(src/libvulformer/execution/architectures)
add_subdirectory(src/libvulformer/execution/facade)

# Canonical lower owner for Vulkan kernel identity/timing and prepared-GEMM
# runtime mechanisms. Metadata remains available in CPU-only builds; execution
# and its shader prerequisites are included only when Vulkan is enabled.
add_library(vulformer_vulkan_runtime_objects OBJECT
    src/libvulformer/execution/vulkan_provider/vulkan_kernel_identity.cpp
    src/libvulformer/execution/vulkan_provider/vulkan_timing.cpp)
set_target_properties(vulformer_vulkan_runtime_objects PROPERTIES
    POSITION_INDEPENDENT_CODE ON)
target_include_directories(vulformer_vulkan_runtime_objects PRIVATE
    include
    src/libvulformer
    external/tlfloat/src/include
    ${CMAKE_BINARY_DIR}/external/tlfloat/include
    external/nlohmann-json/include
    ${CMAKE_CURRENT_BINARY_DIR}/gen_include)
target_link_libraries(vulformer_vulkan_runtime_objects PRIVATE
    vulformer_physical_operation
    vulformer_diagnostic_timing
    vulformer_cpu_execution_runtime)
if(VULFORMER_ENABLE_VULKAN)
    target_sources(vulformer_vulkan_runtime_objects PRIVATE
        src/libvulformer/vulkan_runtime.cpp
        src/libvulformer/vulkan_initialized_buffer_pool.cpp
        src/libvulformer/vulkan_dispatch.cpp
        src/libvulformer/vulkan_gemm.cpp)
    target_compile_definitions(vulformer_vulkan_runtime_objects PRIVATE
        VULFORMER_ENABLE_VULKAN)
    target_include_directories(vulformer_vulkan_runtime_objects PRIVATE
        ${Vulkan_INCLUDE_DIRS})
    target_link_libraries(vulformer_vulkan_runtime_objects PRIVATE
        Vulkan::Vulkan)
    add_dependencies(vulformer_vulkan_runtime_objects
        vulformer_vulkan_shaders)
    set_source_files_properties(
        src/libvulformer/vulkan_gemm.cpp
        PROPERTIES OBJECT_DEPENDS
            "${VULKAN_SHADER_GEN_DIR}/prepared_gemm_fp32.spv.hpp")
endif()

if(VULFORMER_DEVELOPMENT_BUILD AND VULFORMER_ENABLE_VULKAN)
    include(developer/cmake/RuntimeTestHooks.cmake)
endif()

add_library(vulformer_vulkan_runtime_companion STATIC
    $<TARGET_OBJECTS:vulformer_vulkan_runtime_objects>)
target_include_directories(vulformer_vulkan_runtime_companion PUBLIC
    src/libvulformer)
target_link_libraries(vulformer_vulkan_runtime_companion PRIVATE
    vulformer_physical_operation
    vulformer_diagnostic_timing
    vulformer_cpu_execution_runtime
    vulformer_tensor)
if(VULFORMER_ENABLE_VULKAN)
    target_link_libraries(vulformer_vulkan_runtime_companion PRIVATE
        Vulkan::Vulkan)
    # The shared PreparedGemm factory references the Vulkan implementation in
    # every Vulkan-enabled build, including lower CPU-provider consumers.
    target_link_libraries(vulformer_gemm_backend PRIVATE
        vulformer_vulkan_runtime_companion)
endif()

set(VULFORMER_EXECUTION_OBJECT_TARGETS
    vulformer_diagnostic_timing_objects
    vulformer_execution_protocol_objects
    vulformer_restricted_coroutine_objects
    vulformer_request_progression_objects
    vulformer_architecture_semantics_objects
    vulformer_physical_operation_objects
    vulformer_cpu_execution_runtime_objects
    vulformer_cpu_provider_objects
    vulformer_vulkan_runtime_objects
    vulformer_vulkan_provider_objects
    vulformer_scheduler_objects
    vulformer_service_runtime_objects
    vulformer_model_instance_authority_objects
    vulformer_model_instance_objects
    vulformer_model_weight_objects
    vulformer_rotary_model_objects
    ${VULFORMER_ARCHITECTURE_OBJECT_TARGETS}
    vulformer_execution_facade_objects)
set(VULFORMER_EXECUTION_OBJECTS)
foreach(execution_object_target IN LISTS VULFORMER_EXECUTION_OBJECT_TARGETS)
    list(APPEND VULFORMER_EXECUTION_OBJECTS
        $<TARGET_OBJECTS:${execution_object_target}>)
endforeach()

set(VULFORMER_AEXT9_OBJECT_MAP_CONTENT
    "schema|aext9-resolved-object-map-v2\n")
foreach(execution_object_target IN LISTS VULFORMER_EXECUTION_OBJECT_TARGETS)
    string(APPEND VULFORMER_AEXT9_OBJECT_MAP_CONTENT
        "target-object|${execution_object_target}|$<JOIN:$<TARGET_OBJECTS:${execution_object_target}>,\ntarget-object|${execution_object_target}|>\n")
endforeach()
file(GENERATE
    OUTPUT "${CMAKE_BINARY_DIR}/aext9_object_owners_$<CONFIG>.txt"
    CONTENT "${VULFORMER_AEXT9_OBJECT_MAP_CONTENT}")

set(VULFORMER_EXECUTION_MODULE_SOURCES)
foreach(execution_object_target IN LISTS VULFORMER_EXECUTION_OBJECT_TARGETS)
    get_target_property(execution_source_dir
        ${execution_object_target} SOURCE_DIR)
    get_target_property(execution_target_sources
        ${execution_object_target} SOURCES)
    foreach(execution_target_source IN LISTS execution_target_sources)
        if(IS_ABSOLUTE "${execution_target_source}")
            list(APPEND VULFORMER_EXECUTION_MODULE_SOURCES
                "${execution_target_source}")
        else()
            list(APPEND VULFORMER_EXECUTION_MODULE_SOURCES
                "${execution_source_dir}/${execution_target_source}")
        endif()
    endforeach()
endforeach()

# 1. vulformer_core_objects OBJECT library
add_library(vulformer_core_objects OBJECT ${LIB_CORE})
target_include_directories(vulformer_core_objects PRIVATE
    include
    src/libvulformer
    external/tlfloat/src/include
    ${CMAKE_BINARY_DIR}/external/tlfloat/include
    external/nlohmann-json/include
    ${CMAKE_CURRENT_BINARY_DIR}/gen_include
)
target_link_libraries(vulformer_core_objects PRIVATE
    Templarity::templarity pcre2-8-static
    vulformer_diagnostic_timing)
if(VULFORMER_ENABLE_VULKAN)
    target_compile_definitions(
        vulformer_core_objects
        PRIVATE VULFORMER_ENABLE_VULKAN
    )
    target_include_directories(
        vulformer_core_objects
        PRIVATE
            ${CMAKE_CURRENT_BINARY_DIR}/gen_include
            ${Vulkan_INCLUDE_DIRS}
    )
    add_dependencies(vulformer_core_objects vulformer_vulkan_shaders)
    set_source_files_properties(
        src/libvulformer/resident_elementwise.cpp
        PROPERTIES OBJECT_DEPENDS
            "${VULKAN_SHADER_GEN_DIR}/elementwise_mul_fp32.spv.hpp;${VULKAN_SHADER_GEN_DIR}/elementwise_silu_mul_fp32.spv.hpp"
    )

endif()

# Static consumers retain the internal aggregate without the public C API.
# Shared consumers alias the single public image below.
if(NOT VULFORMER_BUILD_SHARED)
    add_library(vulformer_internal STATIC
        $<TARGET_OBJECTS:vulformer_core_objects>
        $<TARGET_OBJECTS:vulformer_gemm_backend_objects>
        $<TARGET_OBJECTS:vulformer_tensor_objects>
        ${VULFORMER_EXECUTION_OBJECTS}
        $<TARGET_OBJECTS:vulformer_checked_objects>
        $<TARGET_OBJECTS:vulformer_bytes_objects>
        $<TARGET_OBJECTS:vulformer_file_io_objects>
        $<TARGET_OBJECTS:vulformer_digest_objects>
        $<TARGET_OBJECTS:vulformer_identity_objects>
        $<TARGET_OBJECTS:vulformer_utf8_objects>
        $<TARGET_OBJECTS:vulformer_json_objects>
        $<TARGET_OBJECTS:vulformer_gguf_format_objects>
        $<TARGET_OBJECTS:vulformer_tokenizer_common_objects>
        $<TARGET_OBJECTS:vulformer_safetensors_objects>
        $<TARGET_OBJECTS:vulformer_mxfp4_representation_objects>
        $<TARGET_OBJECTS:vulformer_four_bit_import_objects>
        $<TARGET_OBJECTS:vulformer_hf_model_objects>
        $<TARGET_OBJECTS:vulformer_gpt_oss_model_objects>
        $<TARGET_OBJECTS:vulformer_gguf_model_objects>)
    target_include_directories(vulformer_internal PUBLIC
        src/libvulformer
        external/tlfloat/src/include
        ${CMAKE_BINARY_DIR}/external/tlfloat/include
        external/nlohmann-json/include
    )
    target_link_libraries(vulformer_internal PRIVATE
        Templarity::templarity pcre2-8-static tlfloat nlohmann_json::nlohmann_json)
endif()

# 3. Existing public vulformer target
add_library(vulformer ${VULFORMER_LIBRARY_TYPE}
    $<TARGET_OBJECTS:vulformer_core_objects>
    $<TARGET_OBJECTS:vulformer_gemm_backend_objects>
    $<TARGET_OBJECTS:vulformer_tensor_objects>
    ${VULFORMER_EXECUTION_OBJECTS}
    $<TARGET_OBJECTS:vulformer_checked_objects>
    $<TARGET_OBJECTS:vulformer_bytes_objects>
    $<TARGET_OBJECTS:vulformer_file_io_objects>
    $<TARGET_OBJECTS:vulformer_digest_objects>
    $<TARGET_OBJECTS:vulformer_identity_objects>
    $<TARGET_OBJECTS:vulformer_utf8_objects>
    $<TARGET_OBJECTS:vulformer_json_objects>
    $<TARGET_OBJECTS:vulformer_gguf_format_objects>
    $<TARGET_OBJECTS:vulformer_tokenizer_common_objects>
    $<TARGET_OBJECTS:vulformer_safetensors_objects>
    $<TARGET_OBJECTS:vulformer_mxfp4_representation_objects>
    $<TARGET_OBJECTS:vulformer_four_bit_import_objects>
    $<TARGET_OBJECTS:vulformer_hf_model_objects>
    $<TARGET_OBJECTS:vulformer_gpt_oss_model_objects>
    $<TARGET_OBJECTS:vulformer_gguf_model_objects>
    ${LIB_CAPI})
target_include_directories(vulformer PUBLIC
    $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/src/libvulformer>
    $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/external/tlfloat/src/include>
    $<BUILD_INTERFACE:${CMAKE_BINARY_DIR}/external/tlfloat/include>
    $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/external/nlohmann-json/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_link_libraries(vulformer PRIVATE
    Templarity::templarity pcre2-8-static tlfloat nlohmann_json::nlohmann_json Threads::Threads)
if(VULFORMER_BUILD_SHARED)
    set_target_properties(vulformer_core_objects PROPERTIES
        POSITION_INDEPENDENT_CODE ON)
    add_library(vulformer_internal ALIAS vulformer)
    # The link map records real input object identities for structural tests;
    # archive-member checks are used only for the static alternative.
    target_link_options(vulformer PRIVATE
        "LINKER:-Map,$<TARGET_FILE:vulformer>.map")
endif()
add_dependencies(vulformer "${VULFORMER_TEMPLARITY_PREREQUISITE_TARGET}")
if(VULFORMER_ENABLE_VULKAN)
    target_compile_definitions(vulformer PUBLIC VULFORMER_ENABLE_VULKAN)
    target_include_directories(vulformer PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/gen_include)
    target_link_libraries(vulformer PUBLIC Vulkan::Vulkan)
    add_dependencies(vulformer bin2c)
endif()

include(cmake/VulformerReferenceUrl.cmake)
find_package(OpenSSL REQUIRED)
# HTTP/TLS/compression are shared by application search, the private reference
# client and its loopback oracle server, never the inference library.
find_package(ZLIB REQUIRED)
include(cmake/VulformerReferenceHttp.cmake)
add_subdirectory(src/libvulformer/io/http)

# Application-private adapters remain outside the Vulformer archives. Their
# local directories own target definitions; the root retains ordered global
# composition and installation.
add_subdirectory(src/controller)
add_subdirectory(src/applications/inference_cli)
add_subdirectory(src/applications/vulformer_chat)

# Keep auxiliary tools available as explicit targets in product builds.
set(vulformer_auxiliary_scope EXCLUDE_FROM_ALL)
if(VULFORMER_DEVELOPMENT_BUILD)
    set(vulformer_auxiliary_scope "")
endif()
foreach(tool IN ITEMS tokenize_cli digit_diffusion_cli pixart_cli consistency_image_cli)
    add_subdirectory(src/applications/${tool} ${vulformer_auxiliary_scope})
endforeach()

install(TARGETS vulformer_chat inference_cli
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
install(DIRECTORY "${CMAKE_SOURCE_DIR}/src/python/assets/"
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/vulformer-chat/assets")
install(DIRECTORY "${CMAKE_SOURCE_DIR}/src/python/browser_licenses/"
    DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/vulformer-chat")
install(FILES "${CMAKE_SOURCE_DIR}/external/cpp-httplib/LICENSE"
    DESTINATION
        "${CMAKE_INSTALL_DATADIR}/licenses/vulformer-chat/cpp-httplib")
install(FILES "${CMAKE_SOURCE_DIR}/external/curl/COPYING"
    DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/vulformer-chat/curl")
install(FILES "${CMAKE_SOURCE_DIR}/external/brotli/LICENSE"
    DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/vulformer-chat/brotli")
install(FILES "${CMAKE_SOURCE_DIR}/external/ada/LICENSE-MIT"
              "${CMAKE_SOURCE_DIR}/external/ada/LICENSE-APACHE"
    DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/vulformer-chat/ada")

install(TARGETS vulformer vulformer_controller
    ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
if(NOT VULFORMER_BUILD_SHARED)
    install(TARGETS templarity
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}/vulformer")
    install(FILES "$<TARGET_FILE:pcre2-8-static>"
        DESTINATION "${CMAKE_INSTALL_LIBDIR}/vulformer"
        RENAME "${CMAKE_STATIC_LIBRARY_PREFIX}vulformer-pcre2${CMAKE_STATIC_LIBRARY_SUFFIX}")
endif()
install(FILES "${CMAKE_SOURCE_DIR}/external/pcre2/LICENCE.md"
    DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/vulformer/pcre2")
install(FILES "${CMAKE_SOURCE_DIR}/external/pcre2/deps/sljit/LICENSE"
    DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/vulformer/pcre2/sljit")
if(EXISTS "${CMAKE_SOURCE_DIR}/LICENSE.txt")
    install(FILES "${CMAKE_SOURCE_DIR}/LICENSE.txt"
        DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/vulformer")
endif()
install(FILES "${CMAKE_SOURCE_DIR}/NOTICE.txt"
    DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/vulformer")
set(VULFORMER_PACKAGE_REQUIRED_LINK_OPTIONS "")
if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    list(APPEND VULFORMER_PACKAGE_REQUIRED_LINK_OPTIONS
        -fsanitize=address -fsanitize=undefined)
endif()
configure_file(
    "${CMAKE_SOURCE_DIR}/cmake/VulformerConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/VulformerConfig.cmake"
    @ONLY)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/VulformerConfig.cmake"
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/Vulformer")

include(cmake/VulformerRuntimeComposition.cmake)
if(VULFORMER_BUILD_SMOKE_TESTS)
    enable_testing()
    add_subdirectory(tests/smoke)
endif()
if(VULFORMER_DEVELOPMENT_BUILD)
    include(developer/cmake/Tests.cmake)
    include(developer/cmake/TestSelection.cmake)
endif()

if(NOT VULFORMER_BUILD_TESTS)
    add_custom_target(vulformer_products ALL
        DEPENDS vulformer inference_cli vulformer_chat
                api1_runtime_composition)
endif()

# Snapshot visible configure settings only after all project/dependency cache
# declarations. This private Chat header is not a runtime cache-file dependency.
# HEX literals preserve arbitrary bytes, including quotes, slashes and lists,
# without implementing another JSON encoder or interpreting generator syntax.
get_cmake_property(VULFORMER_BUILD_CONFIG_KEYS CACHE_VARIABLES)
list(SORT VULFORMER_BUILD_CONFIG_KEYS)
set(VULFORMER_BUILD_CONFIG_ENTRIES "")
set(VULFORMER_BUILD_CONFIG_COUNT 0)
foreach(VULFORMER_BUILD_CONFIG_KEY IN LISTS VULFORMER_BUILD_CONFIG_KEYS)
    get_property(VULFORMER_BUILD_CONFIG_TYPE CACHE
        "${VULFORMER_BUILD_CONFIG_KEY}" PROPERTY TYPE)
    if(NOT VULFORMER_BUILD_CONFIG_TYPE MATCHES "^(BOOL|STRING|PATH|FILEPATH)$")
        continue()
    endif()
    get_property(VULFORMER_BUILD_CONFIG_VALUE CACHE
        "${VULFORMER_BUILD_CONFIG_KEY}" PROPERTY VALUE)
    foreach(VULFORMER_BUILD_CONFIG_PART IN ITEMS KEY VALUE)
        string(HEX "${VULFORMER_BUILD_CONFIG_${VULFORMER_BUILD_CONFIG_PART}}"
            VULFORMER_BUILD_CONFIG_HEX)
        string(REGEX REPLACE "(..)" "\\\\x\\1"
            VULFORMER_BUILD_CONFIG_${VULFORMER_BUILD_CONFIG_PART}_LITERAL
            "${VULFORMER_BUILD_CONFIG_HEX}")
    endforeach()
    string(APPEND VULFORMER_BUILD_CONFIG_ENTRIES
        "        {\"${VULFORMER_BUILD_CONFIG_KEY_LITERAL}\", \"${VULFORMER_BUILD_CONFIG_VALUE_LITERAL}\"},\n")
    math(EXPR VULFORMER_BUILD_CONFIG_COUNT "${VULFORMER_BUILD_CONFIG_COUNT} + 1")
endforeach()
configure_file(cmake/VulformerBuildConfiguration.hpp.in
    "${CMAKE_BINARY_DIR}/gen_include/vulformer_build_configuration.hpp" @ONLY)
target_compile_definitions(vulformer_chat PRIVATE
    "VULFORMER_CHAT_BUILD_CONFIGURATION=\"$<CONFIG>\"")
if(VULFORMER_EDITION STREQUAL "ENTERPRISE")
    target_compile_definitions(vulformer_chat PRIVATE VULFORMER_ENTERPRISE_EDITION)
endif()

# Direct Chat builds also refresh provenance before compiling its consumer.
add_dependencies(vulformer_chat vulformer_build_identity)
