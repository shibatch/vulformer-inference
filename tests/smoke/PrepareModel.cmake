include("${CMAKE_CURRENT_LIST_DIR}/ModelAssets.cmake")
set(prepared OFF)
foreach(entry IN LISTS VULFORMER_SMOKE_MODEL_ASSETS)
    string(REPLACE "|" ";" fields "${entry}")
    list(GET fields 0 identity)
    list(GET fields 2 source_path)
    list(GET fields 3 sha256)
    list(GET fields 4 size)
    list(GET fields 5 url)
    get_filename_component(directory "${source_path}" DIRECTORY)
    if(NOT source_path STREQUAL MODEL_PATH AND NOT directory STREQUAL MODEL_PATH)
        continue()
    endif()
    execute_process(COMMAND "${CMAKE_COMMAND}"
        "-DURL=${url}"
        "-DDESTINATION=${MODEL_ROOT}/${source_path}"
        "-DASSET_IDENTITY=${identity}"
        "-DEXPECTED_SHA256=${sha256}"
        "-DEXPECTED_SIZE=${size}"
        "-DLOCAL_ASSET_DIR=${LOCAL_ASSET_DIR}"
        -P "${CMAKE_CURRENT_LIST_DIR}/../../cmake/download_asset.cmake"
        RESULT_VARIABLE result)
    if(NOT result EQUAL 0)
        message(FATAL_ERROR "Could not prepare smoke model input ${source_path}")
    endif()
    set(prepared ON)
endforeach()
if(NOT prepared)
    message(FATAL_ERROR "No pinned smoke assets for ${MODEL_PATH}")
endif()
if(CHAT_TEMPLATE)
    configure_file("${CHAT_TEMPLATE}" "${MODEL_ROOT}/${MODEL_PATH}/chat_template.jinja" COPYONLY)
endif()
