# Native network mechanics shared by application executors and the existing
# reference host. This is not linked into inference or exported as SDK API.
add_library(vulformer_http STATIC http_transfer.cpp)
target_compile_features(vulformer_http PUBLIC cxx_std_20)
target_include_directories(vulformer_http PUBLIC "${CMAKE_SOURCE_DIR}/src/libvulformer")
target_link_libraries(vulformer_http PRIVATE vulformer_reference_http vulformer_checked)
