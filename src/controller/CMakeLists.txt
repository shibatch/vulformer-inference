# The Controller is optional for embedders. Its Worker dependency is one-way.
add_library(vulformer_controller ${VULFORMER_LIBRARY_TYPE}
    controller_api.cpp session.cpp package.cpp inventory.cpp)
set_target_properties(vulformer_controller PROPERTIES OUTPUT_NAME vulformer-controller)
if(VULFORMER_BUILD_SHARED)
    if(APPLE)
        set_property(TARGET vulformer_controller PROPERTY INSTALL_RPATH "@loader_path")
    else()
        set_property(TARGET vulformer_controller PROPERTY INSTALL_RPATH "$ORIGIN")
    endif()
endif()
target_include_directories(vulformer_controller PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>")
target_link_libraries(vulformer_controller PUBLIC vulformer PRIVATE Threads::Threads OpenSSL::Crypto)
