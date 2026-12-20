# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

cmake_minimum_required(VERSION 3.16)
project(voiceagent_webrtc_aec3 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

get_filename_component(REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(WEBRTC_AEC3_DIR "${REPO_ROOT}/external/webrtc-aec3")
set(MINIAUDIO_DIR "${REPO_ROOT}/external/miniaudio")

if(NOT EXISTS "${WEBRTC_AEC3_DIR}/src/api/echo_canceller3_factory.h")
    message(FATAL_ERROR "WebRTC AEC3 source not found at ${WEBRTC_AEC3_DIR}")
endif()
if(NOT EXISTS "${MINIAUDIO_DIR}/miniaudio.h")
    message(FATAL_ERROR "miniaudio header not found at ${MINIAUDIO_DIR}")
endif()

file(GLOB_RECURSE WEBRTC_AEC3_SRC CONFIGURE_DEPENDS
    "${WEBRTC_AEC3_DIR}/src/*.cc"
    "${WEBRTC_AEC3_DIR}/src/*.c"
    "${WEBRTC_AEC3_DIR}/src/*.cpp"
)

if(NOT (CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64"))
    list(FILTER WEBRTC_AEC3_SRC EXCLUDE REGEX ".*_avx2\\.cc$")
    list(FILTER WEBRTC_AEC3_SRC EXCLUDE REGEX ".*_sse2\\.cc$")
    list(FILTER WEBRTC_AEC3_SRC EXCLUDE REGEX ".*_sse\\.cc$")
endif()

if(NOT (CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64|ARM64"))
    list(FILTER WEBRTC_AEC3_SRC EXCLUDE REGEX ".*_neon\\.cc$")
endif()

# WebRTC compiles specialized kernels separately. Keep the rest of the
# library usable on machines without AVX2 and FMA.
foreach(source IN LISTS WEBRTC_AEC3_SRC)
    if(source MATCHES "_avx2[.]cc$")
        if(MSVC)
            set_source_files_properties("${source}" PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
        else()
            set_source_files_properties("${source}" PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
        endif()
    endif()
endforeach()

add_library(webrtc_aec3_core OBJECT ${WEBRTC_AEC3_SRC})

target_include_directories(webrtc_aec3_core PRIVATE
    "${WEBRTC_AEC3_DIR}/src"
    "${WEBRTC_AEC3_DIR}/src/api"
    "${WEBRTC_AEC3_DIR}/src/base"
    "${WEBRTC_AEC3_DIR}/src/base/rtc_base"
    "${WEBRTC_AEC3_DIR}/src/base/system_wrappers/include"
    "${WEBRTC_AEC3_DIR}/src/base/jsoncpp/include"
    "${WEBRTC_AEC3_DIR}/src/absl"
    "${WEBRTC_AEC3_DIR}/src/audio_processing"
    "${WEBRTC_AEC3_DIR}/src/audio_processing/aec3"
    "${WEBRTC_AEC3_DIR}/src/audio_processing/resampler"
    "${WEBRTC_AEC3_DIR}/src/audio_processing/logging"
    "${WEBRTC_AEC3_DIR}/src/audio_processing/include"
    "${WEBRTC_AEC3_DIR}/src/audio_processing/utility"
    "${WEBRTC_AEC3_DIR}/src/rtc_base/experiments"
    "${WEBRTC_AEC3_DIR}/src/common_audio"
    "${WEBRTC_AEC3_DIR}/src/common_audio/third_party/ooura/fft_size_128"
)

if(APPLE)
    target_compile_definitions(webrtc_aec3_core PRIVATE WEBRTC_MAC WEBRTC_POSIX)
elseif(UNIX AND NOT APPLE)
    target_compile_definitions(webrtc_aec3_core PRIVATE WEBRTC_LINUX WEBRTC_POSIX)
elseif(WIN32)
    target_compile_definitions(webrtc_aec3_core PRIVATE WEBRTC_WIN _USE_MATH_DEFINES NOMINMAX WIN32_LEAN_AND_MEAN)
endif()

if(MSVC)
    target_compile_options(webrtc_aec3_core PRIVATE /W1)
else()
    target_compile_options(webrtc_aec3_core PRIVATE -O3 -Wno-deprecated -fexceptions)
endif()

add_library(miniaudio_obj OBJECT "${CMAKE_CURRENT_SOURCE_DIR}/miniaudio_impl.c")
target_include_directories(miniaudio_obj PRIVATE "${MINIAUDIO_DIR}")
if(NOT MSVC)
    target_compile_options(miniaudio_obj PRIVATE -O3)
endif()

add_library(webrtc_aec3 SHARED
    "${CMAKE_CURRENT_SOURCE_DIR}/webrtc_aec3.cpp"
    $<TARGET_OBJECTS:webrtc_aec3_core>
    $<TARGET_OBJECTS:miniaudio_obj>
)

target_include_directories(webrtc_aec3 PRIVATE
    "${MINIAUDIO_DIR}"
    "${WEBRTC_AEC3_DIR}/src"
    "${WEBRTC_AEC3_DIR}/src/api"
    "${WEBRTC_AEC3_DIR}/src/base"
    "${WEBRTC_AEC3_DIR}/src/base/rtc_base"
    "${WEBRTC_AEC3_DIR}/src/base/system_wrappers/include"
    "${WEBRTC_AEC3_DIR}/src/absl"
    "${WEBRTC_AEC3_DIR}/src/audio_processing"
    "${WEBRTC_AEC3_DIR}/src/audio_processing/include"
    "${WEBRTC_AEC3_DIR}/src/audio_processing/utility"
    "${WEBRTC_AEC3_DIR}/src/common_audio"
)

if(APPLE)
    target_compile_definitions(webrtc_aec3 PRIVATE WEBRTC_MAC WEBRTC_POSIX)
    target_link_libraries(webrtc_aec3 PRIVATE
        "-framework CoreFoundation"
        "-framework CoreAudio"
        "-framework AudioToolbox"
        pthread
        m
    )
elseif(UNIX AND NOT APPLE)
    target_compile_definitions(webrtc_aec3 PRIVATE WEBRTC_LINUX WEBRTC_POSIX)
    target_link_libraries(webrtc_aec3 PRIVATE dl pthread m)
elseif(WIN32)
    set_target_properties(webrtc_aec3 PROPERTIES PREFIX "")
    target_link_libraries(webrtc_aec3 PRIVATE winmm)  # timeGetTime in rtc_base
    target_compile_definitions(webrtc_aec3 PRIVATE WEBRTC_WIN _USE_MATH_DEFINES NOMINMAX WIN32_LEAN_AND_MEAN)
endif()

if(MSVC)
    target_compile_options(webrtc_aec3 PRIVATE /W2)
else()
    target_compile_options(webrtc_aec3 PRIVATE -O3 -Wall -Wno-unused-function -Wno-deprecated-declarations -fvisibility=hidden)
endif()

set_target_properties(webrtc_aec3 PROPERTIES
    OUTPUT_NAME "webrtc_aec3"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    LIBRARY_OUTPUT_DIRECTORY_RELEASE "${CMAKE_CURRENT_SOURCE_DIR}"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_CURRENT_SOURCE_DIR}"
)
