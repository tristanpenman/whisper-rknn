cmake_minimum_required(VERSION 3.20)
project(whisper-rknn VERSION 0.1.0 LANGUAGES C CXX)

set(COPYRIGHT "Copyright (c) 2026 Tristan Penman")
set(IDENTIFIER "com.tristanpenman.whisper-rknn")

# Force out-of-source builds
set(CMAKE_DISABLE_SOURCE_CHANGES ON)
set(CMAKE_DISABLE_IN_SOURCE_BUILD ON)

# C++17 is required
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Avoid language extensions to ensure consistent behavior across compilers
set(CMAKE_CXX_EXTENSIONS OFF)

# FetchContent: Easier than Git submodules
include(FetchContent)

# Default to Debug for single-config generators if user didn't specify anything
get_property(is_multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if(NOT is_multi_config AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Debug CACHE STRING "Build type" FORCE)
endif()

# Address sanitizer
if (ENABLE_ASAN)
    message(STATUS "BUILD WITH ADDRESS SANITIZER")
    set (CMAKE_C_FLAGS_DEBUG "${CMAKE_C_FLAGS_DEBUG} -fno-omit-frame-pointer -fsanitize=address")
    set (CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} -fno-omit-frame-pointer -fsanitize=address")
    set (CMAKE_LINKER_FLAGS_DEBUG "${CMAKE_LINKER_FLAGS_DEBUG} -fno-omit-frame-pointer -fsanitize=address")
endif ()

# -----------------------------------------------------------------------------
# build config
# -----------------------------------------------------------------------------

if(ANDROID)
    set(WHISPER_RKNN_ARCH ${CMAKE_ANDROID_ARCH_ABI})
else()
    if(CMAKE_SIZEOF_VOID_P EQUAL 8)
        set(WHISPER_RKNN_ARCH aarch64)
    else()
        set(WHISPER_RKNN_ARCH armhf)
    endif()
endif()

# -----------------------------------------------------------------------------
# rknn runtime
# -----------------------------------------------------------------------------

set(DEFAULT_RKNN_RUNTIME_LIB
    ${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/rknpu2/${CMAKE_SYSTEM_NAME}/${WHISPER_RKNN_ARCH}/librknnrt.so)
set(RKNN_RUNTIME_LIB ${DEFAULT_RKNN_RUNTIME_LIB} CACHE FILEPATH
    "Path to librknnrt.so for the selected target")
set(RKNN_INCLUDE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/rknpu2/include CACHE PATH
    "Path containing rknn_api.h")

if(NOT EXISTS ${RKNN_RUNTIME_LIB})
    message(FATAL_ERROR
        "RKNN runtime library not found: ${RKNN_RUNTIME_LIB}. "
        "Set -DRKNN_RUNTIME_LIB=<path-to-librknnrt.so> (for Android use arm64-v8a runtime).")
endif()

if(NOT EXISTS ${RKNN_INCLUDE_DIR}/rknn_api.h)
    message(FATAL_ERROR
        "RKNN headers not found in ${RKNN_INCLUDE_DIR}. "
        "Set -DRKNN_INCLUDE_DIR=<path-containing-rknn_api.h>.")
endif()

# -----------------------------------------------------------------------------
# onnx runtime
# -----------------------------------------------------------------------------

option(ENABLE_ONNX_RUNTIME "Build the onnx-runtime backend" ON)

if(ENABLE_ONNX_RUNTIME)
    if((CMAKE_SYSTEM_NAME STREQUAL "Linux" AND WHISPER_RKNN_ARCH STREQUAL "aarch64") OR
    (ANDROID AND WHISPER_RKNN_ARCH STREQUAL "arm64-v8a"))
        set(ONNXRUNTIME_PATH "${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/onnxruntime")
        add_library(ONNXRuntime::ONNXRuntime SHARED IMPORTED)
    else()
        message(FATAL_ERROR "ONNX Runtime not available for the current platform.")
    endif()
endif()

# -----------------------------------------------------------------------------
# JSON for Modern C++
# -----------------------------------------------------------------------------

FetchContent_Declare(nlohmann_json
    GIT_REPOSITORY https://github.com/nlohmann/json.git
    GIT_TAG v3.12.0
)
FetchContent_MakeAvailable(nlohmann_json)

# -----------------------------------------------------------------------------
# libsndfile
# -----------------------------------------------------------------------------

set(LIBSNDFILE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/libsndfile)
set(LIBSNDFILE_INCLUDES ${LIBSNDFILE_PATH}/include)
set(LIBSNDFILE ${LIBSNDFILE_PATH}/${CMAKE_SYSTEM_NAME}/${WHISPER_RKNN_ARCH}/libsndfile.a)

# -----------------------------------------------------------------------------
# fftw
# -----------------------------------------------------------------------------

set(LIBFFTW_PATH ${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/fftw)
set(LIBFFTW_INCLUDES ${LIBFFTW_PATH}/include )
set(LIBFFTW ${LIBFFTW_PATH}/${CMAKE_SYSTEM_NAME}/${WHISPER_RKNN_ARCH}/libfftw3f.a)

# -----------------------------------------------------------------------------
# whisper_rknn
# -----------------------------------------------------------------------------

add_executable(whisper-rknn
    cpp/src/audio_utils.cc
    cpp/src/file_utils.cc
    cpp/src/logger.cc
    cpp/src/main.cc
    cpp/src/process.cc
    cpp/src/rknn_utils.cc
    cpp/src/string_utils.cc
    cpp/src/whisper_rknn.cc
)

add_executable(whisper-rknn-streaming
    cpp/src/audio_utils.cc
    cpp/src/candidate.c
    cpp/src/file_utils.cc
    cpp/src/local_agreement.cc
    cpp/src/logger.cc
    cpp/src/process.cc
    cpp/src/rknn_utils.cc
    cpp/src/streaming.cc
    cpp/src/string_utils.cc
    cpp/src/whisper_rknn.cc
)

# candidate.c exposes a C++ API despite retaining the requested .c filename.
set_source_files_properties(cpp/src/candidate.c PROPERTIES LANGUAGE CXX)

if(WHISPER_RKNN_ARCH STREQUAL "aarch64" OR WHISPER_RKNN_ARCH STREQUAL "arm64-v8a")
    target_compile_definitions(whisper-rknn PRIVATE ENABLE_NEON=1)
    target_compile_definitions(whisper-rknn-streaming PRIVATE ENABLE_NEON=1)
else()
    target_compile_definitions(whisper-rknn PRIVATE ENABLE_NEON=0)
    target_compile_definitions(whisper-rknn-streaming PRIVATE ENABLE_NEON=0)
endif()

target_include_directories(whisper-rknn PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${LIBFFTW_INCLUDES}
    ${LIBSNDFILE_INCLUDES}
    ${LIBTIMER_INCLUDES}
    ${RKNN_INCLUDE_DIR}
)

target_include_directories(whisper-rknn-streaming PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${LIBFFTW_INCLUDES}
    ${LIBSNDFILE_INCLUDES}
    ${LIBTIMER_INCLUDES}
    ${RKNN_INCLUDE_DIR}
)

target_link_libraries(whisper-rknn
    ${RKNN_RUNTIME_LIB}
    ${LIBFFTW}
    ${LIBSNDFILE}
    nlohmann_json::nlohmann_json
)

target_link_libraries(whisper-rknn-streaming
    ${RKNN_RUNTIME_LIB}
    ${LIBFFTW}
    ${LIBSNDFILE}
    nlohmann_json::nlohmann_json
)

if (ENABLE_ONNX_RUNTIME)
    set_target_properties(ONNXRuntime::ONNXRuntime PROPERTIES
        IMPORTED_LOCATION "${ONNXRUNTIME_PATH}/${CMAKE_SYSTEM_NAME}/${WHISPER_RKNN_ARCH}/libonnxruntime.so"
        INTERFACE_INCLUDE_DIRECTORIES "${ONNXRUNTIME_PATH}/include"
    )
    add_library(whisper-onnx STATIC cpp/src/whisper_onnx.cc)
    target_link_libraries(whisper-onnx PRIVATE ONNXRuntime::ONNXRuntime)
    # Keep the runtime optional until the batch CLI references its symbols.
    target_link_libraries(whisper-rknn
        whisper-onnx
        -Wl,--push-state,--as-needed
        ONNXRuntime::ONNXRuntime
        -Wl,--pop-state
    )
endif()

if (CMAKE_SYSTEM_NAME STREQUAL "Android")
    target_link_libraries(whisper-rknn
        log
    )
    target_link_libraries(whisper-rknn-streaming log)
endif()

if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # The bundled FFTW archive was built without -fPIC. Debian's cross compiler
    # links PIE executables by default, so explicitly request a non-PIE link.
    include(CheckPIESupported)
    check_pie_supported(LANGUAGES CXX)
    set_target_properties(whisper-rknn PROPERTIES POSITION_INDEPENDENT_CODE OFF)
    set_target_properties(whisper-rknn-streaming PROPERTIES POSITION_INDEPENDENT_CODE OFF)

    set(THREADS_PREFER_PTHREAD_FLAG ON)
    find_package(Threads REQUIRED)
    target_link_libraries(whisper-rknn Threads::Threads)
    target_link_libraries(whisper-rknn-streaming Threads::Threads)
endif()

# -----------------------------------------------------------------------------
# Tests
# -----------------------------------------------------------------------------

include(CTest)

if(BUILD_TESTING)
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
    set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)

    FetchContent_Declare(googletest
        GIT_REPOSITORY https://github.com/google/googletest.git
        GIT_TAG v1.17.0
    )
    FetchContent_MakeAvailable(googletest)

    add_executable(whisper-rknn-tests
        cpp/src/audio_utils.cc
        cpp/src/candidate.c
        cpp/src/file_utils.cc
        cpp/src/local_agreement.cc
        cpp/src/logger.cc
        cpp/src/process.cc
        cpp/src/string_utils.cc
        cpp/tests/audio_utils_test.cc
        cpp/tests/candidate_test.cc
        cpp/tests/file_utils_test.cc
        cpp/tests/local_agreement_test.cc
        cpp/tests/process_test.cc
        cpp/tests/string_utils_test.cc
    )

    target_link_libraries(whisper-rknn-tests PRIVATE
        # The bundled Android FFTW archive contains a benchmark main object, so
        # resolve main from GoogleTest before the linker examines that archive.
        GTest::gtest_main
        ${LIBSNDFILE}
        ${LIBFFTW}
        nlohmann_json::nlohmann_json
    )

    target_include_directories(whisper-rknn-tests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/cpp/src
        ${LIBSNDFILE_INCLUDES}
        ${LIBFFTW_INCLUDES}
    )

    if(WHISPER_RKNN_ARCH STREQUAL "aarch64" OR WHISPER_RKNN_ARCH STREQUAL "arm64-v8a")
        target_compile_definitions(whisper-rknn-tests PRIVATE ENABLE_NEON=1)
    else()
        target_compile_definitions(whisper-rknn-tests PRIVATE ENABLE_NEON=0)
    endif()

    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        set_target_properties(whisper-rknn-tests PROPERTIES POSITION_INDEPENDENT_CODE OFF)
    endif()
endif()

message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")
message(STATUS "Generator: ${CMAKE_GENERATOR} (multi-config: ${is_multi_config})")
message(STATUS "Target: ${WHISPER_RKNN_ARCH}")
message(STATUS "RKNN runtime: ${RKNN_RUNTIME_LIB}")
