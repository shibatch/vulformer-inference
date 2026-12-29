cmake_minimum_required(VERSION 3.18)

if(NOT DEFINED SOURCE_DIR OR NOT DEFINED OUTPUT)
    message(FATAL_ERROR "Build identity requires SOURCE_DIR and OUTPUT")
endif()

# This runs once per build, not just when CMake regenerates its build graph.
# Public trees carry their tag, even when unpacked inside another checkout.
set(VULFORMER_RELEASE_VERSION "")
set(VULFORMER_BUILD_GIT_COMMIT "unknown")
set(VULFORMER_BUILD_SOURCE_MODIFIED -1)
if(EXISTS "${SOURCE_DIR}/VERSION")
    file(READ "${SOURCE_DIR}/VERSION" VULFORMER_RELEASE_VERSION)
    string(STRIP "${VULFORMER_RELEASE_VERSION}" VULFORMER_RELEASE_VERSION)
    if(NOT VULFORMER_RELEASE_VERSION MATCHES "^v[0-9]+[.][0-9]+[.][0-9]+(-[a-zA-Z0-9][a-zA-Z0-9.-]*)?$")
        message(FATAL_ERROR "Invalid public release VERSION")
    endif()
elseif(EXISTS "${SOURCE_DIR}/.git")
    find_package(Git QUIET)
endif()
if(NOT VULFORMER_RELEASE_VERSION AND EXISTS "${SOURCE_DIR}/.git" AND GIT_FOUND)
    execute_process(COMMAND "${GIT_EXECUTABLE}" rev-parse --verify HEAD
        WORKING_DIRECTORY "${SOURCE_DIR}"
        RESULT_VARIABLE VULFORMER_BUILD_GIT_RESULT
        OUTPUT_VARIABLE VULFORMER_BUILD_GIT_HEAD
        OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET TIMEOUT 10)
    if(VULFORMER_BUILD_GIT_RESULT STREQUAL "0" AND
       VULFORMER_BUILD_GIT_HEAD MATCHES "^[0-9a-f]+$")
        set(VULFORMER_BUILD_GIT_COMMIT "${VULFORMER_BUILD_GIT_HEAD}")
        execute_process(COMMAND "${GIT_EXECUTABLE}" status --porcelain
            WORKING_DIRECTORY "${SOURCE_DIR}"
            RESULT_VARIABLE VULFORMER_BUILD_GIT_STATUS_RESULT
            OUTPUT_VARIABLE VULFORMER_BUILD_GIT_STATUS
            OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET TIMEOUT 10)
        if(VULFORMER_BUILD_GIT_STATUS_RESULT STREQUAL "0")
            if(VULFORMER_BUILD_GIT_STATUS STREQUAL "")
                set(VULFORMER_BUILD_SOURCE_MODIFIED 0)
            else()
                set(VULFORMER_BUILD_SOURCE_MODIFIED 1)
            endif()
        endif()
    endif()
endif()

get_filename_component(output_directory "${OUTPUT}" DIRECTORY)
file(MAKE_DIRECTORY "${output_directory}")
# configure_file preserves the output timestamp when the identity is unchanged.
configure_file("${CMAKE_CURRENT_LIST_DIR}/VulformerBuildIdentity.hpp.in"
    "${OUTPUT}" @ONLY)
