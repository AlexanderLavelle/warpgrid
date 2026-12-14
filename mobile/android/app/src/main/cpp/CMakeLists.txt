cmake_minimum_required(VERSION 3.22.1)
project(warpgrid_android LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(WARPGRID_ENABLE_VULKAN "Enable Vulkan SPIR-V offload in libwarpgrid_android.so" ON)
set(WARPGRID_ARM64_MARCH "-march=armv8.2-a+dotprod+fp16+i8mm" CACHE STRING "ARM64 march flags")

get_filename_component(WARPGRID_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../../../../.." ABSOLUTE)
set(WARPGRID_SRC "${WARPGRID_ROOT}/src")

if(NOT EXISTS "${WARPGRID_SRC}/version_stamp.hpp")
    file(WRITE "${WARPGRID_SRC}/version_stamp.hpp" "#pragma once\n#define WARPGRID_VERSION \"android\"\n")
endif()

add_library(warpgrid_android SHARED
    "${WARPGRID_SRC}/android/warpgrid_jni.cpp"
)

target_include_directories(warpgrid_android PRIVATE "${WARPGRID_SRC}")

target_compile_definitions(warpgrid_android PRIVATE
    WARPGRID_NO_CUDA=1
    WARPGRID_ANDROID=1
    WARPGRID_ANDROID_JNI=1
)

target_compile_options(warpgrid_android PRIVATE
    -O3
    -Wall
    -Wno-unused-function
    -fPIC
    -fvisibility=hidden
)

if(ANDROID_ABI STREQUAL "arm64-v8a" AND WARPGRID_ARM64_MARCH)
    target_compile_options(warpgrid_android PRIVATE ${WARPGRID_ARM64_MARCH})
endif()

target_link_options(warpgrid_android PRIVATE
    -Wl,-z,max-page-size=16384
)

target_link_libraries(warpgrid_android PRIVATE
    log
    dl
    android
)

if(WARPGRID_ENABLE_VULKAN)
    target_compile_definitions(warpgrid_android PRIVATE WARPGRID_VULKAN=1)
    target_link_options(warpgrid_android PRIVATE
    -Wl,-z,max-page-size=16384
)

target_link_libraries(warpgrid_android PRIVATE vulkan)
endif()
