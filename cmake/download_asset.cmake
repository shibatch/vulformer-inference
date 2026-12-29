if(NOT URL)
    message(FATAL_ERROR "URL is not set.")
endif()
if(NOT DESTINATION)
    message(FATAL_ERROR "DESTINATION is not set.")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/asset_integrity.cmake")
vulformer_validate_sha256("${EXPECTED_SHA256}" METADATA_ERROR)
if(NOT ASSET_IDENTITY OR METADATA_ERROR OR
   NOT EXPECTED_SIZE MATCHES "^[0-9]+$")
    message(FATAL_ERROR "Downloaded asset integrity metadata is invalid.")
endif()

function(verify_asset PATH LABEL REMOVE_ON_ERROR)
    vulformer_verify_asset("${PATH}" "${EXPECTED_SHA256}" "${EXPECTED_SIZE}"
                           ERROR_TEXT)
    if(ERROR_TEXT)
        if(REMOVE_ON_ERROR)
            file(REMOVE "${PATH}")
        endif()
        message(FATAL_ERROR
            "Downloaded asset integrity mismatch for ${ASSET_IDENTITY} '${LABEL}': ${ERROR_TEXT}")
    endif()
endfunction()

function(lock_downloads LOCK_PATH)
    get_filename_component(LOCK_DIR "${LOCK_PATH}" DIRECTORY)
    file(MAKE_DIRECTORY "${LOCK_DIR}")
    file(LOCK "${LOCK_PATH}" GUARD PROCESS TIMEOUT 600 RESULT_VARIABLE LOCK_RESULT)
    if(NOT LOCK_RESULT EQUAL 0)
        message(FATAL_ERROR
            "Timed out waiting for serialized asset downloads at '${LOCK_PATH}': ${LOCK_RESULT}")
    endif()
endfunction()

get_filename_component(DEST_DIR "${DESTINATION}" DIRECTORY)
file(MAKE_DIRECTORY "${DEST_DIR}")

# The workspace lock covers its .part file even when builds select different
# input directories. Always acquire it before the runner-wide original lock.
get_filename_component(DOWNLOAD_LOCK
    "${CMAKE_CURRENT_LIST_DIR}/../asset/.vulformer-download.lock"
    ABSOLUTE)
lock_downloads("${DOWNLOAD_LOCK}")
set(ORIGINAL_ASSET "${DESTINATION}")
if(LOCAL_ASSET_DIR)
    if(NOT IS_ABSOLUTE "${LOCAL_ASSET_DIR}")
        message(FATAL_ERROR "The local test asset directory must be absolute.")
    endif()
    set(ORIGINAL_ASSET "${LOCAL_ASSET_DIR}/${EXPECTED_SHA256}")
    lock_downloads("${LOCAL_ASSET_DIR}/.vulformer-originals.lock")
endif()

if(EXISTS "${DESTINATION}")
    verify_asset("${DESTINATION}" "${DESTINATION}" OFF)
    return()
endif()

set(SHOULD_DOWNLOAD ON)
if(LOCAL_ASSET_DIR AND EXISTS "${ORIGINAL_ASSET}")
    vulformer_verify_asset("${ORIGINAL_ASSET}" "${EXPECTED_SHA256}" "${EXPECTED_SIZE}"
                           LOCAL_ASSET_ERROR)
    if(LOCAL_ASSET_ERROR)
        message(WARNING
            "Local test asset '${ORIGINAL_ASSET}' cannot supply ${ASSET_IDENTITY}: ${LOCAL_ASSET_ERROR}")
    else()
        set(SHOULD_DOWNLOAD OFF)
    endif()
endif()

if(SHOULD_DOWNLOAD)
    message(STATUS "Downloading ${URL} to ${ORIGINAL_ASSET}...")
    set(TEMP_PATH "${ORIGINAL_ASSET}.part")
    if(EXISTS "${TEMP_PATH}")
        file(REMOVE "${TEMP_PATH}")
    endif()

    # Build Authorization header if token is available
    set(DOWNLOAD_ARGS "")
    set(VULFORMER_HF_TOKEN "$ENV{HF_TOKEN}")
    if(NOT VULFORMER_HF_TOKEN STREQUAL "")
        list(APPEND DOWNLOAD_ARGS HTTPHEADER "Authorization: Bearer ${VULFORMER_HF_TOKEN}")
    endif()

    set(DOWNLOAD_SUCCEEDED OFF)
    foreach(DOWNLOAD_ATTEMPT RANGE 1 3)
        file(REMOVE "${TEMP_PATH}")
        file(
            DOWNLOAD
            "${URL}"
            "${TEMP_PATH}"
            STATUS DOWNLOAD_STATUS
            TIMEOUT 300
            INACTIVITY_TIMEOUT 60
            TLS_VERIFY ON
            SHOW_PROGRESS
            ${DOWNLOAD_ARGS}
        )
        list(GET DOWNLOAD_STATUS 0 DOWNLOAD_CODE)
        list(GET DOWNLOAD_STATUS 1 DOWNLOAD_MESSAGE)
        if(DOWNLOAD_CODE EQUAL 0)
            set(DOWNLOAD_SUCCEEDED ON)
            break()
        endif()
        file(REMOVE "${TEMP_PATH}")
        if(DOWNLOAD_ATTEMPT LESS 3)
            message(WARNING
                "Asset download attempt ${DOWNLOAD_ATTEMPT}/3 failed for "
                "'${URL}': ${DOWNLOAD_MESSAGE}; retrying serially")
            execute_process(COMMAND "${CMAKE_COMMAND}" -E sleep 1)
        endif()
    endforeach()

    if(NOT DOWNLOAD_SUCCEEDED)
        message(FATAL_ERROR
            "Failed to download required Hugging Face asset from '${URL}': "
            "${DOWNLOAD_MESSAGE}")
    endif()

    # Double check temporary file
    if(NOT EXISTS "${TEMP_PATH}")
        message(FATAL_ERROR "Failed to download Hugging Face asset: temporary file ${TEMP_PATH} was not created.")
    endif()

    file(SIZE "${TEMP_PATH}" TEMP_SIZE)
    if(TEMP_SIZE EQUAL 0)
        file(REMOVE "${TEMP_PATH}")
        message(FATAL_ERROR "Downloaded Hugging Face asset is empty (size 0).")
    endif()

    # Check if downloaded file is an LFS pointer
    file(READ "${TEMP_PATH}" TEMP_FIRST_BYTES LIMIT 100)
    if(TEMP_FIRST_BYTES MATCHES "^version https://git-lfs")
        file(REMOVE "${TEMP_PATH}")
        message(FATAL_ERROR "Downloaded Hugging Face asset from '${URL}' is a Git LFS pointer instead of real binary content.")
    endif()

    verify_asset("${TEMP_PATH}" "${DESTINATION}" ON)

    # Atomically rename
    file(RENAME "${TEMP_PATH}" "${ORIGINAL_ASSET}")
    message(STATUS "Successfully downloaded and verified ${ORIGINAL_ASSET}")
endif()

if(LOCAL_ASSET_DIR)
    configure_file("${ORIGINAL_ASSET}" "${DESTINATION}.part" COPYONLY)
    file(RENAME "${DESTINATION}.part" "${DESTINATION}")
    message(STATUS "Installed verified local test asset ${DESTINATION}")
endif()
