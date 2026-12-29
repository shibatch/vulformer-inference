# Select the host shader compiler. Keep the qualified system tool when possible;
# otherwise build a pinned stable release, independently of runtime/Debug flags.
set(VULFORMER_GLSLANG_MINIMUM_VERSION "16.2.0")
set(VULFORMER_GLSLANG_DEPENDENCY "")
if(NOT GLSLANG_VALIDATOR)
    find_program(GLSLANG_VALIDATOR NAMES glslangValidator glslang)
endif()

set(VULFORMER_GLSLANG_VERSION "")
if(GLSLANG_VALIDATOR)
    if(NOT EXISTS "${GLSLANG_VALIDATOR}")
        message(FATAL_ERROR "Provided GLSLANG_VALIDATOR path does not exist: ${GLSLANG_VALIDATOR}")
    endif()
    execute_process(COMMAND "${GLSLANG_VALIDATOR}" --version
        OUTPUT_VARIABLE GLSLANG_VERSION_OUT ERROR_VARIABLE GLSLANG_VERSION_ERR
        RESULT_VARIABLE GLSLANG_VERSION_RES TIMEOUT 10)
    if(GLSLANG_VERSION_RES EQUAL 0 AND
       GLSLANG_VERSION_OUT MATCHES "Glslang Version: [0-9]+:([0-9]+[.][0-9]+[.][0-9]+)")
        set(VULFORMER_GLSLANG_VERSION "${CMAKE_MATCH_1}")
    endif()
endif()

if(NOT VULFORMER_GLSLANG_VERSION OR
   VULFORMER_GLSLANG_VERSION VERSION_LESS VULFORMER_GLSLANG_MINIMUM_VERSION)
    if(CMAKE_VERSION VERSION_LESS "3.22.1")
        message(FATAL_ERROR
            "Building stable glslang requires CMake >= 3.22.1; upgrade CMake or provide GLSLANG_VALIDATOR >= ${VULFORMER_GLSLANG_MINIMUM_VERSION}")
    endif()
    message(STATUS
        "glslang '${GLSLANG_VALIDATOR}' version '${VULFORMER_GLSLANG_VERSION}' is missing, unreadable or older than ${VULFORMER_GLSLANG_MINIMUM_VERSION}; building stable glslang 16.6.0")
    include(ExternalProject)
    if(POLICY CMP0135)
        cmake_policy(SET CMP0135 NEW)
    endif()
    include(ProcessorCount)
    ProcessorCount(VULFORMER_GLSLANG_JOBS)
    if(NOT VULFORMER_GLSLANG_JOBS)
        set(VULFORMER_GLSLANG_JOBS 1)
    endif()
    set(VULFORMER_GLSLANG_BUILD "${CMAKE_BINARY_DIR}/_deps/glslang-build")
    set(GLSLANG_VALIDATOR "${VULFORMER_GLSLANG_BUILD}/bin/glslang${CMAKE_EXECUTABLE_SUFFIX}")
    ExternalProject_Add(vulformer_glslang
        PREFIX "${CMAKE_BINARY_DIR}/_deps/glslang"
        SOURCE_DIR "${CMAKE_SOURCE_DIR}/external/glslang"
        DOWNLOAD_DIR "${CMAKE_SOURCE_DIR}/external/downloads"
        BINARY_DIR "${VULFORMER_GLSLANG_BUILD}"
        DOWNLOAD_COMMAND "${CMAKE_COMMAND}"
            "-DSOURCE_DIR=<SOURCE_DIR>" "-DDOWNLOAD_DIR=<DOWNLOAD_DIR>"
            "-DURL=https://codeload.github.com/KhronosGroup/glslang/tar.gz/refs/tags/16.6.0"
            "-DSHA256=9c09b901149c729df745057dafa815278aaa101b84d2b6e14f16a42de52f97f2"
            -P "${CMAKE_CURRENT_LIST_DIR}/download_native_dependency.cmake"
        UPDATE_COMMAND ""
        CMAKE_ARGS -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF
            -DGLSLANG_TESTS=OFF -DGLSLANG_ENABLE_INSTALL=OFF
            -DBUILD_EXTERNAL=OFF -DENABLE_OPT=OFF -DENABLE_HLSL=OFF
            -DCMAKE_RUNTIME_OUTPUT_DIRECTORY=<BINARY_DIR>/bin
            -DCMAKE_RUNTIME_OUTPUT_DIRECTORY_RELEASE=<BINARY_DIR>/bin
        BUILD_COMMAND "${CMAKE_COMMAND}" --build <BINARY_DIR>
            --config Release --target glslang-standalone
            --parallel "${VULFORMER_GLSLANG_JOBS}"
        BUILD_BYPRODUCTS "${GLSLANG_VALIDATOR}"
        INSTALL_COMMAND "")
    set(VULFORMER_GLSLANG_DEPENDENCY vulformer_glslang)
    set(VULFORMER_GLSLANG_VERSION "16.6.0")
endif()
message(STATUS "Selected glslang: ${GLSLANG_VALIDATOR} (${VULFORMER_GLSLANG_VERSION})")
