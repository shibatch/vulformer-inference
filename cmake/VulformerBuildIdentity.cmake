# Declare this before the rest of the build graph so normal builds queue the
# provenance capture immediately. Consumers must also depend on this target,
# including direct target builds which do not run ALL.
function(vulformer_add_build_identity)
    add_custom_target(vulformer_build_identity ALL
        COMMAND "${CMAKE_COMMAND}"
            "-DSOURCE_DIR=${CMAKE_SOURCE_DIR}"
            "-DOUTPUT=${CMAKE_BINARY_DIR}/gen_include/vulformer_build_identity.hpp"
            -P "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/GenerateBuildIdentity.cmake"
        BYPRODUCTS "${CMAKE_BINARY_DIR}/gen_include/vulformer_build_identity.hpp"
        COMMENT "Capturing Vulformer build source identity"
        VERBATIM)
endfunction()
