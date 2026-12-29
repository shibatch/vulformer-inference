function(vulformer_configure_architecture_target target)
    set_target_properties(${target} PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_include_directories(${target} PRIVATE
        "${CMAKE_SOURCE_DIR}/include"
        "${CMAKE_SOURCE_DIR}/src/libvulformer"
        "${CMAKE_SOURCE_DIR}/external/tlfloat/src/include"
        "${CMAKE_BINARY_DIR}/external/tlfloat/include"
        "${CMAKE_SOURCE_DIR}/external/nlohmann-json/include"
        "${CMAKE_BINARY_DIR}/gen_include")
    if(VULFORMER_ENABLE_VULKAN)
        target_compile_definitions(${target} PRIVATE VULFORMER_ENABLE_VULKAN)
        target_include_directories(${target} PRIVATE ${Vulkan_INCLUDE_DIRS})
    endif()
endfunction()

function(vulformer_register_architecture_role target family role)
    if(NOT TARGET ${target})
        message(FATAL_ERROR
            "architecture role '${family}/${role}' names missing target '${target}'")
    endif()
    get_property(registered_targets GLOBAL
        PROPERTY VULFORMER_ARCHITECTURE_ROLE_TARGETS)
    if("${target}" IN_LIST registered_targets)
        message(FATAL_ERROR
            "architecture target '${target}' has more than one role registration")
    endif()
    set_target_properties(${target} PROPERTIES
        VULFORMER_ARCHITECTURE_FAMILY "${family}"
        VULFORMER_ARCHITECTURE_ROLE "${role}")
    set_property(GLOBAL APPEND PROPERTY
        VULFORMER_ARCHITECTURE_ROLE_TARGETS "${target}")
    get_target_property(target_type ${target} TYPE)
    if(target_type STREQUAL "OBJECT_LIBRARY")
        set_property(GLOBAL APPEND PROPERTY
            VULFORMER_ARCHITECTURE_ROLE_OBJECT_TARGETS "${target}")
    endif()
endfunction()

function(vulformer_register_architecture_family family)
    cmake_parse_arguments(FAMILY "STANDALONE" "" "TARGETS" ${ARGN})
    if(FAMILY_UNPARSED_ARGUMENTS OR NOT FAMILY_TARGETS)
        message(FATAL_ERROR
            "architecture family '${family}' has an invalid target registration")
    endif()
    get_property(registered_families GLOBAL
        PROPERTY VULFORMER_ARCHITECTURE_FAMILIES)
    if("${family}" IN_LIST registered_families)
        message(FATAL_ERROR
            "architecture family '${family}' is registered more than once")
    endif()

    set(has_package FALSE)
    set(has_semantic FALSE)
    set(has_service FALSE)
    set(family_targets_seen)
    foreach(target IN LISTS FAMILY_TARGETS)
        if("${target}" IN_LIST family_targets_seen)
            message(FATAL_ERROR
                "architecture family '${family}' repeats target '${target}'")
        endif()
        list(APPEND family_targets_seen "${target}")
        if(NOT TARGET ${target})
            message(FATAL_ERROR
                "architecture family '${family}' names missing target '${target}'")
        endif()
        get_target_property(target_family ${target}
            VULFORMER_ARCHITECTURE_FAMILY)
        get_target_property(target_role ${target}
            VULFORMER_ARCHITECTURE_ROLE)
        if(NOT target_family OR NOT target_role)
            message(FATAL_ERROR
                "architecture family '${family}' names unregistered role target '${target}'")
        endif()
        if(NOT target_family STREQUAL family AND
                NOT target_family STREQUAL "common")
            message(FATAL_ERROR
                "architecture family '${family}' names foreign target '${target}'")
        endif()
        if(target_role STREQUAL "package" OR
                target_role STREQUAL "package-adapter" OR
                target_role STREQUAL "package-provider-adapter")
            set(has_package TRUE)
        endif()
        if(target_role STREQUAL "semantic" OR
                target_role STREQUAL "model-operation" OR
                target_role STREQUAL "semantic-physical" OR
                target_role STREQUAL "semantic-provider-preparation")
            set(has_semantic TRUE)
        endif()
        if(target_role STREQUAL "service" OR
                target_role STREQUAL "paged-service")
            set(has_service TRUE)
        endif()
        set_property(TARGET ${target} APPEND PROPERTY
            VULFORMER_ARCHITECTURE_FAMILY_MEMBERSHIPS "${family}")
    endforeach()
    if(NOT has_package OR NOT has_semantic OR (NOT FAMILY_STANDALONE AND NOT has_service))
        message(FATAL_ERROR
            "architecture family '${family}' does not register the required package, semantic, and service roles (service is required for serving families)")
    endif()
    set_property(GLOBAL APPEND PROPERTY
        VULFORMER_ARCHITECTURE_FAMILIES "${family}")
endfunction()

add_subdirectory(common)
add_subdirectory(paged_transformer)
add_subdirectory(deepseek)
add_subdirectory(vision)
add_subdirectory(digit_diffusion)
add_subdirectory(pixart)
add_subdirectory(consistency_image)
add_subdirectory(diffusion_gemma)
get_property(VULFORMER_LOWER_ARCHITECTURE_TARGETS GLOBAL
    PROPERTY VULFORMER_ARCHITECTURE_ROLE_TARGETS)
get_property(VULFORMER_LOWER_ARCHITECTURE_OBJECT_TARGETS GLOBAL
    PROPERTY VULFORMER_ARCHITECTURE_ROLE_OBJECT_TARGETS)
if(NOT VULFORMER_LOWER_ARCHITECTURE_TARGETS)
    message(FATAL_ERROR "no lower architecture role target was registered")
endif()
foreach(target IN LISTS VULFORMER_LOWER_ARCHITECTURE_TARGETS)
    get_target_property(target_family ${target}
        VULFORMER_ARCHITECTURE_FAMILY)
    get_target_property(target_memberships ${target}
        VULFORMER_ARCHITECTURE_FAMILY_MEMBERSHIPS)
    if(NOT target_family STREQUAL "common" AND
            NOT "${target_memberships}" STREQUAL "${target_family}")
        message(FATAL_ERROR
            "architecture role target ${target} must belong exactly once to its family '${target_family}', got '${target_memberships}'")
    endif()

    get_target_property(direct_dependencies ${target} LINK_LIBRARIES)
    foreach(dependency IN LISTS direct_dependencies)
        if(dependency MATCHES "^vulformer_[A-Za-z0-9_]+$" AND
                NOT TARGET ${dependency})
            message(FATAL_ERROR
                "architecture target ${target} names stale Vulformer target ${dependency}")
        endif()
    endforeach()
endforeach()
add_subdirectory(composition)
get_property(VULFORMER_ARCHITECTURE_OBJECT_TARGETS GLOBAL
    PROPERTY VULFORMER_ARCHITECTURE_ROLE_OBJECT_TARGETS)

foreach(target IN LISTS VULFORMER_LOWER_ARCHITECTURE_OBJECT_TARGETS)
    get_target_property(direct_dependencies ${target} LINK_LIBRARIES)
    if("vulformer_architecture_composition_objects" IN_LIST direct_dependencies)
        message(FATAL_ERROR
            "lower architecture target ${target} depends on upper composition")
    endif()
endforeach()

set(VULFORMER_LOWER_ARCHITECTURE_OBJECTS)
foreach(target IN LISTS VULFORMER_LOWER_ARCHITECTURE_OBJECT_TARGETS)
    list(APPEND VULFORMER_LOWER_ARCHITECTURE_OBJECTS
        $<TARGET_OBJECTS:${target}>)
endforeach()

set(VULFORMER_ARCHITECTURE_OBJECT_TARGETS
    "${VULFORMER_ARCHITECTURE_OBJECT_TARGETS}" PARENT_SCOPE)

if(VULFORMER_DEVELOPMENT_BUILD)
    include("${CMAKE_CURRENT_SOURCE_DIR}/tester/Tests.cmake")
endif()
