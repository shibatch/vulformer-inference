# Native HTTP dependency shared by application search and the Qwen reference
# host through io/http. Keep the historical private target names. Pin the stable
# source so ordinary raw-query and decompression behavior is not optional on a
# machine without libcurl development files. No command-line curl is installed.
include(ExternalProject)
include(ProcessorCount)
ProcessorCount(VULFORMER_HTTP_JOBS)
if(NOT VULFORMER_HTTP_JOBS)
    # The native hardware count is unavailable.
    set(VULFORMER_HTTP_JOBS 1)
endif()
set(VULFORMER_HTTP_PREFIX "${CMAKE_BINARY_DIR}/_deps/reference-http-install")
file(MAKE_DIRECTORY "${VULFORMER_HTTP_PREFIX}/include")
# libcurl owns Content-Encoding handling; provide its native Brotli decoder
# privately and deterministically, without building an encoder or CLI. Source
# acquisition shares the same locked transaction as the other reference libs.
ExternalProject_Add(vulformer_reference_brotli_build
    PREFIX "${CMAKE_BINARY_DIR}/_deps/reference-brotli"
    SOURCE_DIR "${CMAKE_SOURCE_DIR}/external/brotli"
    DOWNLOAD_DIR "${CMAKE_SOURCE_DIR}/external/downloads"
    BINARY_DIR "${CMAKE_BINARY_DIR}/_deps/reference-brotli-build"
    DOWNLOAD_COMMAND "${CMAKE_COMMAND}"
        "-DDEPENDENCY_NAME=brotli" "-DSOURCE_SENTINEL=CMakeLists.txt"
        "-DSOURCE_DIR=<SOURCE_DIR>" "-DDOWNLOAD_DIR=<DOWNLOAD_DIR>"
        "-DURL=https://codeload.github.com/google/brotli/tar.gz/refs/tags/v1.2.1"
        "-DSHA256=98d35d11a78dc453aebb7d10c3748f3f73ff78c8267c0dc697b8631f67bf7e8f"
        -P "${CMAKE_CURRENT_LIST_DIR}/download_native_dependency.cmake"
    UPDATE_COMMAND ""
    INSTALL_DIR "${VULFORMER_HTTP_PREFIX}"
    BUILD_COMMAND "${CMAKE_COMMAND}" --build <BINARY_DIR>
        --target brotlidec --parallel "${VULFORMER_HTTP_JOBS}"
    CMAKE_ARGS
        -DCMAKE_BUILD_TYPE=Release -DCMAKE_POSITION_INDEPENDENT_CODE=ON
        -DBUILD_SHARED_LIBS=OFF -DBROTLI_BUILD_TOOLS=OFF -DBROTLI_DISABLE_TESTS=ON
    # Upstream's full install includes its encoder. Stage only the decoder,
    # common archive and public headers required by curl's FindBrotli contract.
    INSTALL_COMMAND "${CMAKE_COMMAND}" -E make_directory <INSTALL_DIR>/lib
        COMMAND "${CMAKE_COMMAND}" -E copy_directory <SOURCE_DIR>/c/include <INSTALL_DIR>/include
        COMMAND "${CMAKE_COMMAND}" -E copy
            <BINARY_DIR>/libbrotlidec.a <BINARY_DIR>/libbrotlicommon.a <INSTALL_DIR>/lib
    BUILD_BYPRODUCTS
        "${VULFORMER_HTTP_PREFIX}/lib/libbrotlidec.a"
        "${VULFORMER_HTTP_PREFIX}/lib/libbrotlicommon.a")
ExternalProject_Add(vulformer_reference_http_build
    DEPENDS vulformer_reference_brotli_build
    PREFIX "${CMAKE_BINARY_DIR}/_deps/reference-http"
    SOURCE_DIR "${CMAKE_SOURCE_DIR}/external/curl"
    DOWNLOAD_DIR "${CMAKE_SOURCE_DIR}/external/downloads"
    BINARY_DIR "${CMAKE_BINARY_DIR}/_deps/reference-http-build"
    DOWNLOAD_COMMAND "${CMAKE_COMMAND}"
        "-DDEPENDENCY_NAME=curl" "-DSOURCE_SENTINEL=CMakeLists.txt"
        "-DSOURCE_DIR=<SOURCE_DIR>" "-DDOWNLOAD_DIR=<DOWNLOAD_DIR>"
        "-DURL=https://github.com/curl/curl/releases/download/curl-8_23_0/curl-8.23.0.tar.xz"
        "-DSHA256=8dadd7d2536a314f982ad05a651b713f426bf7d02cc2c76cffb9796f2218e6c5"
        -P "${CMAKE_CURRENT_LIST_DIR}/download_native_dependency.cmake"
    UPDATE_COMMAND ""
    INSTALL_DIR "${VULFORMER_HTTP_PREFIX}"
    BUILD_COMMAND "${CMAKE_COMMAND}" --build <BINARY_DIR>
        --parallel "${VULFORMER_HTTP_JOBS}"
    CMAKE_ARGS
        "-DCMAKE_INSTALL_PREFIX=<INSTALL_DIR>"
        "-DCMAKE_INSTALL_LIBDIR=lib"
        -DCMAKE_BUILD_TYPE=Release -DCMAKE_POSITION_INDEPENDENT_CODE=ON
        -DBUILD_SHARED_LIBS=OFF -DBUILD_STATIC_LIBS=ON -DBUILD_TESTING=OFF
        -DBUILD_CURL_EXE=OFF -DBUILD_LIBCURL_DOCS=OFF -DBUILD_MISC_DOCS=OFF
        -DENABLE_CURL_MANUAL=OFF -DCURL_USE_OPENSSL=ON -DCURL_ZLIB=ON
        -DCURL_BROTLI=ON -DBROTLI_USE_STATIC_LIBS=ON
        "-DBROTLI_INCLUDE_DIR=${VULFORMER_HTTP_PREFIX}/include"
        "-DBROTLIDEC_LIBRARY=${VULFORMER_HTTP_PREFIX}/lib/libbrotlidec.a"
        "-DBROTLICOMMON_LIBRARY=${VULFORMER_HTTP_PREFIX}/lib/libbrotlicommon.a"
        -DCURL_ZSTD=OFF -DCURL_USE_LIBPSL=OFF
        -DCURL_USE_LIBSSH2=OFF -DCURL_USE_LIBSSH=OFF -DUSE_LIBIDN2=OFF
        -DUSE_NGHTTP2=OFF -DCURL_USE_GSSAPI=OFF -DCURL_DISABLE_LDAP=ON
    BUILD_BYPRODUCTS "${VULFORMER_HTTP_PREFIX}/lib/libcurl.a")
add_library(vulformer_reference_http INTERFACE)
add_dependencies(vulformer_reference_http vulformer_reference_http_build)
target_include_directories(vulformer_reference_http INTERFACE
    "${VULFORMER_HTTP_PREFIX}/include")
target_compile_definitions(vulformer_reference_http INTERFACE CURL_STATICLIB)
target_link_libraries(vulformer_reference_http INTERFACE
    "${VULFORMER_HTTP_PREFIX}/lib/libcurl.a"
    "${VULFORMER_HTTP_PREFIX}/lib/libbrotlidec.a"
    "${VULFORMER_HTTP_PREFIX}/lib/libbrotlicommon.a"
    OpenSSL::SSL OpenSSL::Crypto ZLIB::ZLIB Threads::Threads ${CMAKE_DL_LIBS})
