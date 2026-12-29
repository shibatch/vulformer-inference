# Select build headers independently of the installed Vulkan loader and driver.
# Compile the declarations used by production and optional attention tests;
# declaring an extension does not require a device to support that extension.
include(CheckCXXSourceCompiles)
include(CMakePushCheckState)
include("${CMAKE_CURRENT_LIST_DIR}/VulformerPinnedSources.cmake")
function(vulformer_check_vulkan_headers HEADER_ROOT RESULT)
    set(${RESULT} FALSE PARENT_SCOPE)
    if(NOT EXISTS "${HEADER_ROOT}/vulkan/vulkan.hpp")
        return()
    endif()
    cmake_push_check_state(RESET)
    set(CMAKE_REQUIRED_INCLUDES "${HEADER_ROOT}")
    # An SDK can be upgraded in place, so recheck rather than retaining a stale probe.
    unset(VULFORMER_VULKAN_HEADERS_PROBE CACHE)
    check_cxx_source_compiles([=[
#include <vulkan/vulkan.hpp>
int main() {
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cooperative{};
    VkPhysicalDeviceCooperativeMatrix2FeaturesNV cooperative2{};
    VkCooperativeMatrixFlexibleDimensionsPropertiesNV matrixShape{};
    PFN_vkGetPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV shapes{};
    VkPhysicalDeviceShader64BitIndexingFeaturesEXT indexing64{};
    VkPhysicalDeviceShaderBfloat16FeaturesKHR bfloat16{};
    vk::PhysicalDeviceShaderBfloat16FeaturesKHR cpp_bfloat16{};
    (void)cooperative; (void)cooperative2; (void)matrixShape; (void)shapes;
    (void)bfloat16; (void)cpp_bfloat16;
    return 0;
}
    ]=] VULFORMER_VULKAN_HEADERS_PROBE)
    cmake_pop_check_state()

    set(${RESULT} "${VULFORMER_VULKAN_HEADERS_PROBE}" PARENT_SCOPE)
endfunction()

function(vulformer_acquire_vulkan_headers RESULT)
    file(MAKE_DIRECTORY "${CMAKE_SOURCE_DIR}/external")
    # Independent build directories share this checkout. Protect its inspection
    # and first population together so no configure consumes a partial clone.
    # Declaration probes and Git/file I/O depend on compiler/header/repository
    # size and network latency, not a fixed time bound. Normal target compilation
    # and usable installed-header selection do not hold this lock.
    file(LOCK "${CMAKE_SOURCE_DIR}/external/.vulkan-headers.lock" GUARD FUNCTION)
    set(VULFORMER_LOCAL_HEADERS "${CMAKE_SOURCE_DIR}/external/Vulkan-Headers/include")
    vulformer_check_vulkan_headers("${VULFORMER_LOCAL_HEADERS}"
        VULFORMER_LOCAL_HEADERS_USABLE)
    if(VULFORMER_LOCAL_HEADERS_USABLE)
        message(STATUS "Reusing Vulkan headers: ${VULFORMER_LOCAL_HEADERS}")
    else()
        message(STATUS "Vulkan headers '${Vulkan_INCLUDE_DIR}' lack required declarations; preparing Vulkan-Headers SDK 1.4.363.0")
        vulformer_require_pinned_source(vulkan-headers Vulkan-Headers include/vulkan/vulkan.hpp
            KhronosGroup/Vulkan-Headers 6802bb4733b63ed5efd3adb308a6c885ef180ea1
            2b81a1e947fb573fec4f1c30b302fd60ff99a962862b6c616df5d59f0404b784
            REPLACE_EXISTING)
        vulformer_check_vulkan_headers("${VULFORMER_LOCAL_HEADERS}"
            VULFORMER_LOCAL_HEADERS_USABLE)
        if(NOT VULFORMER_LOCAL_HEADERS_USABLE)
            message(FATAL_ERROR
                "Fetched Vulkan headers cannot compile: ${VULFORMER_LOCAL_HEADERS}; see CMake's compiler check log")
        endif()
    endif()
    set(${RESULT} "${VULFORMER_LOCAL_HEADERS}" PARENT_SCOPE)
endfunction()

find_package(Vulkan QUIET)
vulformer_check_vulkan_headers("${Vulkan_INCLUDE_DIR}"
    VULFORMER_VULKAN_HEADERS_USABLE)
if(NOT VULFORMER_VULKAN_HEADERS_USABLE)
    vulformer_acquire_vulkan_headers(Vulkan_INCLUDE_DIR)
    set(Vulkan_INCLUDE_DIR "${Vulkan_INCLUDE_DIR}" CACHE PATH "Vulkan include directory" FORCE)
    # FindVulkan may already have created these targets for the older SDK.
    foreach(VULFORMER_VULKAN_TARGET IN ITEMS Vulkan::Vulkan Vulkan::Headers)
        if(TARGET "${VULFORMER_VULKAN_TARGET}")
            set_target_properties("${VULFORMER_VULKAN_TARGET}" PROPERTIES
                INTERFACE_INCLUDE_DIRECTORIES "${Vulkan_INCLUDE_DIR}")
        endif()
    endforeach()
endif()
find_package(Vulkan REQUIRED)
message(STATUS "Selected Vulkan headers: ${Vulkan_INCLUDE_DIR}")
