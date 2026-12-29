find_package(Python3 REQUIRED COMPONENTS Interpreter)

option(VULFORMER_SMOKE_ALL_MODELS "Check all pinned tiny text-generation smoke models" OFF)
set(VULFORMER_SMOKE_KV_STORAGE "f32" CACHE STRING "KV format for CLI teacher forcing")
set_property(CACHE VULFORMER_SMOKE_KV_STORAGE PROPERTY STRINGS f32 q10 q8 q4)
set(VULFORMER_SMOKE_LOGIT_TOLERANCE "auto" CACHE STRING "Absolute logit tolerance or auto for per-model KV limits")
set(VULFORMER_SMOKE_VULKAN_DEVICE "auto" CACHE STRING "Vulkan device for installed smoke tests")
if(VULFORMER_ENABLE_VULKAN AND NOT VULFORMER_SMOKE_VULKAN_DEVICE MATCHES "^(auto|[dio]vulkan:[0-9]+)$")
    message(FATAL_ERROR "Expected auto or a Vulkan device selector for VULFORMER_SMOKE_VULKAN_DEVICE")
endif()
set(smoke_model_root "${CMAKE_CURRENT_BINARY_DIR}/model")
set(smoke_cache "$ENV{VULFORMER_LOCAL_ASSET_DIR}")
if(NOT smoke_cache AND IS_DIRECTORY "${CMAKE_SOURCE_DIR}/external/downloads/models")
    set(smoke_cache "${CMAKE_SOURCE_DIR}/external/downloads/models")
endif()
set(smoke_source_assets "${smoke_cache}" CACHE PATH
    "Directory of pinned model files named by SHA-256")

# Each supported tiny text model repository is represented by one package.
# Fields: test case | asset path | Vulkan support.
set(smoke_models "gemma4|tinygemma4text3m|ON")
if(VULFORMER_SMOKE_ALL_MODELS)
    list(APPEND smoke_models
        "gemma4-moe|tinygemma4moe3m|ON"
        "gemma3|tinygemma3-2m|ON"
        "gemma|tinygemma1m.F32.gguf|ON"
        "qwen3|tinyqwen3-2m|ON"
        "qwen3-moe|tinyqwen3moe2m|ON"
        "qwen3-next|tinyqwen3next3m|ON"
        "qwen35|tinyqwen35dense2m/hf|ON"
        "deepseek-v2|tinydeepseekv2-3m|ON"
        "deepseek-v3|tinydeepseekv3-3m|OFF"
        "gpt-oss|tinygptossmoe3m|ON"
        "gpt2|tinygpt1m.F32.gguf|ON"
        "llama4|tinyllama4gpt2m|ON"
        "llama|tiny1m.F32.gguf|ON"
        "llama-bpe|tinybpe1m.F32.gguf|ON"
        "llama-mqa|tinymqa1m.F32.gguf|ON"
        "mixtral|tinymoe2m.F32.gguf|ON"
        "mixtral-ja|tinymoeja2m.F32.gguf|ON")
endif()

foreach(model IN LISTS smoke_models)
    string(REPLACE "|" ";" fields "${model}")
    list(GET fields 0 name)
    list(GET fields 1 model_path)
    list(GET fields 2 model_vulkan)
    set(chat_args)
    set(chat_template "")
    if(name STREQUAL "gemma4")
        set(chat_args --chat)
        # Use Templarity's qualified exact source so Chat works without a worker.
        set(chat_template
            "${CMAKE_SOURCE_DIR}/external/templarity/fixtures/t6/gemma4/standard.jinja")
    endif()
    add_test(NAME PublicSmoke-${name}-prepare COMMAND "${CMAKE_COMMAND}"
        "-DMODEL_ROOT=${smoke_model_root}"
        "-DMODEL_PATH=${model_path}"
        "-DCHAT_TEMPLATE=${chat_template}"
        "-DLOCAL_ASSET_DIR=${smoke_source_assets}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/PrepareModel.cmake")
    set_tests_properties(PublicSmoke-${name}-prepare PROPERTIES
        FIXTURES_SETUP "public_smoke_${name}" LABELS public-smoke TIMEOUT 600)

    set(devices cpu)
    if(VULFORMER_ENABLE_VULKAN AND model_vulkan)
        list(APPEND devices "${VULFORMER_SMOKE_VULKAN_DEVICE}")
    endif()
    foreach(device IN LISTS devices)
        string(REPLACE ":" "-" label "${device}")
        add_test(NAME PublicSmoke-${name}-${label}
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/run.py"
                --bin "${CMAKE_INSTALL_FULL_BINDIR}" --case "${name}"
                --model "${smoke_model_root}/${model_path}" --device "${device}"
                --kv-storage "${VULFORMER_SMOKE_KV_STORAGE}"
                --logit-tolerance "${VULFORMER_SMOKE_LOGIT_TOLERANCE}"
                --edition "${VULFORMER_EDITION}" ${chat_args})
        set_tests_properties(PublicSmoke-${name}-${label} PROPERTIES
            FIXTURES_REQUIRED "public_smoke_${name}" LABELS public-smoke TIMEOUT 360)
    endforeach()
endforeach()
