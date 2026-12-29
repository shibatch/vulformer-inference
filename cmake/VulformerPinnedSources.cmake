include_guard(GLOBAL)

# A populated Git submodule (or an explicitly supplied local source tree)
# is usable in place. Archive installs use the same pins without requiring Git.
function(vulformer_require_pinned_source NAME DIRECTORY SENTINEL REPOSITORY REVISION SHA256)
    set(source "${CMAKE_SOURCE_DIR}/external/${DIRECTORY}")
    if(NOT ARGN AND EXISTS "${source}/${SENTINEL}" AND
       NOT EXISTS "${source}/.vulformer-source.sha256")
        return()
    endif()
    execute_process(
        COMMAND "${CMAKE_COMMAND}"
            "-DDEPENDENCY_NAME=${NAME}"
            "-DSOURCE_SENTINEL=${SENTINEL}"
            "-DSOURCE_DIR=${source}"
            "-DDOWNLOAD_DIR=${CMAKE_SOURCE_DIR}/external/downloads"
            "-DURL=https://codeload.github.com/${REPOSITORY}/legacy.tar.gz/${REVISION}"
            "-DSHA256=${SHA256}"
            -P "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/download_native_dependency.cmake"
        RESULT_VARIABLE result)
    if(NOT result EQUAL 0)
        message(FATAL_ERROR "Unable to prepare ${NAME} at ${REVISION}. Supply the pinned sources in '${source}' or the verified archive in external/downloads.")
    endif()
endfunction()

function(vulformer_prepare_product_sources)
    vulformer_require_pinned_source(tlfloat tlfloat CMakeLists.txt
        shibatch/tlfloat 3d986fbac6998b2c4f579459468a9a98c90a80d5
        2b8b003ce50b61d2bed668de5be78a09f18ab249f08fd04c052c446649bbcd91)
    vulformer_require_pinned_source(cpp-httplib cpp-httplib CMakeLists.txt
        yhirose/cpp-httplib 008e107d0fcddee7cb96dc5ad3c3189fd090e40a
        db7cf04b8fec222be99cae5abf59c15aef3742087a0a0ed84f67ad7bcc69c1d4)
    vulformer_require_pinned_source(nlohmann-json nlohmann-json CMakeLists.txt
        nlohmann/json 484483acad6d562306efc9b3c6d413404f1b1f8a
        c95eea76051b66e919191e6e5cae495802e4f466c53e0380a0cb9e02b0da5983)
    vulformer_require_pinned_source(pcre2 pcre2 CMakeLists.txt
        PCRE2Project/pcre2 6f9d7c1373262c541324a16a358785b33ef116cf
        7cd5149a330cd5bdecc9c17e2c667561c2977aa322c1ff67c1a07198a453e1d1)
    vulformer_require_pinned_source(sljit pcre2/deps/sljit sljit_src/sljitLir.c
        zherczeg/sljit de0259c7aaf36aa40cba8014f3fad3edde9307f9
        5618a21720471e0fcf839cb3f628db6558b99385bdc1a80d9f18337c5f794de1)
    vulformer_require_pinned_source(templarity templarity CMakeLists.txt
        shibatch/Templarity 601f304ec4a6d58d3fb10316bb7887310678fff8
        ee2160d9ac9220458bd4543c86e96d2d6423d0ae64d063b576ba9887ade633e9)
endfunction()
