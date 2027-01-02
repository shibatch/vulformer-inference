set(API1_STAGE_STAMP "${API1_STAGE_PREFIX}/.installed")
set(API1_STAGE_BINDIR "${API1_STAGE_PREFIX}/${CMAKE_INSTALL_BINDIR}")
set(API1_STAGED_NATIVE_MODEL_SERVICE
    "${API1_STAGE_BINDIR}/test_native_model_service")
set(API1_STAGE_DEPENDENCIES vulformer vulformer_controller inference_cli)
set(API1_STAGE_BYPRODUCTS
    "${API1_STAGE_PREFIX}/${CMAKE_INSTALL_LIBDIR}/${VULFORMER_LIBRARY_FILENAME}"
    "${API1_STAGE_PREFIX}/${CMAKE_INSTALL_LIBDIR}/${VULFORMER_CONTROLLER_LIBRARY_FILENAME}"
    "${API1_STAGE_BINDIR}/vulformer-cli")
set(API1_STAGE_TEST_COPY_COMMANDS)
if(VULFORMER_BUILD_TESTS)
    list(APPEND API1_STAGE_DEPENDENCIES
        test_native_chat_service test_native_model_service)
    list(APPEND API1_STAGE_BYPRODUCTS
        "${API1_STAGE_BINDIR}/test_native_chat_service"
        "${API1_STAGED_NATIVE_MODEL_SERVICE}")
    list(APPEND API1_STAGE_TEST_COPY_COMMANDS
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different
            "$<TARGET_FILE:test_native_chat_service>"
            "${API1_STAGE_BINDIR}/test_native_chat_service"
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different
            "$<TARGET_FILE:test_native_model_service>"
            "${API1_STAGED_NATIVE_MODEL_SERVICE}")
endif()
list(APPEND API1_STAGE_DEPENDENCIES
    vulformer_chat
    vulformer_chat_native_adapter
    "${CMAKE_SOURCE_DIR}/src/applications/vulformer_chat/vulformer_chat.cpp"
    "${CMAKE_SOURCE_DIR}/src/applications/vulformer_chat/web_chat_native_adapter.hpp"
    "${CMAKE_SOURCE_DIR}/src/applications/vulformer_chat/web_chat_native_adapter.cpp"
    "${CMAKE_SOURCE_DIR}/src/python/assets/index.html"
    "${CMAKE_SOURCE_DIR}/src/python/assets/app.js"
    "${CMAKE_SOURCE_DIR}/src/python/assets/app-shell.js"
    "${CMAKE_SOURCE_DIR}/src/python/assets/models-view.js"
    "${CMAKE_SOURCE_DIR}/src/python/assets/browser-ui.js"
    "${CMAKE_SOURCE_DIR}/src/python/assets/responses-client.js"
    "${CMAKE_SOURCE_DIR}/src/python/assets/agent-client.js"
    "${CMAKE_SOURCE_DIR}/src/python/assets/coding-agent.js"
    "${CMAKE_SOURCE_DIR}/src/python/assets/coding-libraries.json"
    "${CMAKE_SOURCE_DIR}/src/python/assets/coding-workspace.js"
    "${CMAKE_SOURCE_DIR}/src/python/assets/coding-execution.js"
    "${CMAKE_SOURCE_DIR}/src/python/assets/coding-run.html"
    "${CMAKE_SOURCE_DIR}/src/python/assets/coding-run.js"
    "${CMAKE_SOURCE_DIR}/src/python/assets/coding-sandbox.html"
    "${CMAKE_SOURCE_DIR}/src/python/assets/translation-core.js"
    "${CMAKE_SOURCE_DIR}/src/python/assets/translation-view.js"
    "${CMAKE_SOURCE_DIR}/src/python/assets/styles.css"
    "${CMAKE_SOURCE_DIR}/src/python/assets/status.html"
    "${CMAKE_SOURCE_DIR}/src/python/assets/status.css"
    "${CMAKE_SOURCE_DIR}/src/python/assets/status.js"
    "${CMAKE_SOURCE_DIR}/src/python/assets/asset-manifest.json"
    "${CMAKE_SOURCE_DIR}/src/python/assets/vendor/eventsource-parser.js"
    "${CMAKE_SOURCE_DIR}/src/python/assets/vendor/idb.js"
    "${CMAKE_SOURCE_DIR}/src/python/browser_licenses/vulformer-web-BSL-1.0/LICENSE"
    "${CMAKE_SOURCE_DIR}/src/python/browser_licenses/eventsource-parser-3.1.0/LICENSE"
    "${CMAKE_SOURCE_DIR}/src/python/browser_licenses/idb-8.0.3/LICENSE")
list(APPEND API1_STAGE_BYPRODUCTS
    "${API1_STAGE_BINDIR}/vulformer-server")
# Product staging follows the same policy as an explicit install. The test
# stage provisions its required worker separately when install can defer it.
set(API1_STAGE_INSTALL_COMMAND "${CMAKE_COMMAND}")
if(VULFORMER_BUILD_TESTS AND NOT TEMPLARITY_FALLBACK_POLICY STREQUAL "REQUIRED")
    list(APPEND API1_STAGE_INSTALL_COMMAND
        -E env TEMPLARITY_CPACK_STAGING=1 "${CMAKE_COMMAND}")
endif()
add_custom_command(
    OUTPUT "${API1_STAGE_STAMP}"
    BYPRODUCTS ${API1_STAGE_BYPRODUCTS}
    COMMAND "${CMAKE_COMMAND}" -E rm -rf "${API1_STAGE_PREFIX}"
    COMMAND ${API1_STAGE_INSTALL_COMMAND} --install "${CMAKE_CURRENT_BINARY_DIR}"
            --prefix "${API1_STAGE_PREFIX}"
    ${API1_STAGE_TEST_COPY_COMMANDS}
    COMMAND "${CMAKE_COMMAND}" -E touch "${API1_STAGE_STAMP}"
    DEPENDS ${API1_STAGE_DEPENDENCIES}
            "${CMAKE_SOURCE_DIR}/include/vulformer/vulformer.h"
            "${CMAKE_SOURCE_DIR}/include/vulformer/vulformer_controller.h"
            "${CMAKE_SOURCE_DIR}/include/vulformer/vulformer_model.h"
            "${CMAKE_SOURCE_DIR}/include/vulformer/vulformer_service.h"
            "${CMAKE_SOURCE_DIR}/include/vulformer/output_constraint.hpp"
            "${CMAKE_SOURCE_DIR}/cmake/VulformerConfig.cmake.in"
            "${VULFORMER_TEMPLARITY_INSTALL_SCRIPT}"
    VERBATIM)
add_custom_target(api1_staged_install DEPENDS "${API1_STAGE_STAMP}")

set(API1_RUNTIME_COMPOSITION_STAMP "${API1_STAGE_STAMP}")
if(VULFORMER_DEVELOPMENT_BUILD)
    set(API1_RUNTIME_STAMP "${API1_STAGE_PREFIX}/.runtime-ready")
    add_custom_command(
        OUTPUT "${API1_RUNTIME_STAMP}"
        COMMAND "${CMAKE_COMMAND}"
            "-DPREFIX=${API1_STAGE_PREFIX}"
            "-DMAINTENANCE_RELATIVE=${VULFORMER_TEMPLARITY_MAINTENANCE_MODULE_RELATIVE}"
            "-DMANAGED_ROOT_RELATIVE=${VULFORMER_TEMPLARITY_MANAGED_ROOT_RELATIVE}"
            "-DINTERPRETER=${TEMPLARITY_FALLBACK_INTERPRETER}"
            "-DWHEELHOUSE=${TEMPLARITY_FALLBACK_WHEELHOUSE}"
            -DALLOW_ACQUISITION=ON
            -P "${CMAKE_SOURCE_DIR}/cmake/ProvisionTemplarityTestRoot.cmake"
        COMMAND "${CMAKE_COMMAND}" -E touch "${API1_RUNTIME_STAMP}"
        DEPENDS "${API1_STAGE_STAMP}"
                "${CMAKE_SOURCE_DIR}/cmake/ProvisionTemplarityTestRoot.cmake"
        VERBATIM)
    if(VULFORMER_BUILD_TESTS)
        set(API1_RUNTIME_COMPOSITION_STAMP "${API1_RUNTIME_STAMP}")
    endif()
endif()
add_custom_target(api1_runtime_composition DEPENDS "${API1_RUNTIME_COMPOSITION_STAMP}")
