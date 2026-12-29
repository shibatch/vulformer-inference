# Native WHATWG URL parsing shared by application search and its reference
# host. Match Node22.22.1's Ada3.3.0 without introducing Node or the optional
# Python amalgamation step into the native build/runtime.
include(ExternalProject)
include(ProcessorCount)
ProcessorCount(VULFORMER_URL_JOBS)
if(NOT VULFORMER_URL_JOBS)
    # Native hardware count is unavailable; keep one dependency compiler lane.
    set(VULFORMER_URL_JOBS 1)
endif()
set(VULFORMER_URL_PREFIX "${CMAKE_BINARY_DIR}/_deps/reference-url-install")
file(MAKE_DIRECTORY "${VULFORMER_URL_PREFIX}/include")
ExternalProject_Add(vulformer_reference_url_build
    PREFIX "${CMAKE_BINARY_DIR}/_deps/reference-url"
    SOURCE_DIR "${CMAKE_SOURCE_DIR}/external/ada"
    DOWNLOAD_DIR "${CMAKE_SOURCE_DIR}/external/downloads"
    BINARY_DIR "${CMAKE_BINARY_DIR}/_deps/reference-url-build"
    DOWNLOAD_COMMAND "${CMAKE_COMMAND}"
        "-DDEPENDENCY_NAME=ada" "-DSOURCE_SENTINEL=CMakeLists.txt"
        "-DSOURCE_DIR=<SOURCE_DIR>" "-DDOWNLOAD_DIR=<DOWNLOAD_DIR>"
        "-DURL=https://codeload.github.com/ada-url/ada/tar.gz/refs/tags/v3.3.0"
        "-DSHA256=75565e2d4cc8e3ce2dd7927f5c75cc5ebbd3b620468cb0226501dae68d8fe1cd"
        -P "${CMAKE_CURRENT_LIST_DIR}/download_native_dependency.cmake"
    UPDATE_COMMAND ""
    INSTALL_DIR "${VULFORMER_URL_PREFIX}"
    BUILD_COMMAND "${CMAKE_COMMAND}" --build <BINARY_DIR>
        --target ada --parallel "${VULFORMER_URL_JOBS}"
    CMAKE_ARGS
        # A child default /usr/bin/c++ may still be older than the explicitly
        # selected parent compiler and lack constexpr std::string support.
        "-DCMAKE_C_COMPILER:FILEPATH=${CMAKE_C_COMPILER}"
        "-DCMAKE_CXX_COMPILER:FILEPATH=${CMAKE_CXX_COMPILER}"
        "-DCMAKE_INSTALL_PREFIX=<INSTALL_DIR>"
        "-DCMAKE_INSTALL_LIBDIR=lib"
        -DCMAKE_BUILD_TYPE=Release -DCMAKE_POSITION_INDEPENDENT_CODE=ON
        -DBUILD_SHARED_LIBS=OFF -DBUILD_TESTING=OFF
        -DADA_TESTING=OFF -DADA_BENCHMARKS=OFF -DADA_TOOLS=OFF
        -DADA_BUILD_SINGLE_HEADER_LIB=OFF -DADA_USE_SIMDUTF=OFF
        -DADA_INCLUDE_URL_PATTERN=OFF -DCMAKE_DISABLE_FIND_PACKAGE_Python3=ON
    BUILD_BYPRODUCTS "${VULFORMER_URL_PREFIX}/lib/libada.a")
add_library(vulformer_reference_url INTERFACE)
add_dependencies(vulformer_reference_url vulformer_reference_url_build)
target_include_directories(vulformer_reference_url INTERFACE
    "${VULFORMER_URL_PREFIX}/include")
target_link_libraries(vulformer_reference_url INTERFACE
    "${VULFORMER_URL_PREFIX}/lib/libada.a")
