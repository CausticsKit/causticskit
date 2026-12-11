# Flags for first-party targets, through the build interface only.
add_library(csk_options INTERFACE)

set(_csk_gnu_warnings
    -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion -Wdouble-promotion
    -Wnon-virtual-dtor -Wold-style-cast -Wcast-align -Woverloaded-virtual -Wformat=2
    -Wimplicit-fallthrough)
# GCC 12 to 14 warn falsely inside std::vector::resize at -O2 and above (GCC PR 108860).
if(NOT (CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 15))
    list(APPEND _csk_gnu_warnings -Wnull-dereference)
endif()
if(CAUSTICSKIT_WARNINGS_AS_ERRORS)
    list(APPEND _csk_gnu_warnings -Werror)
endif()

target_compile_options(csk_options INTERFACE
    $<$<AND:$<COMPILE_LANGUAGE:C,CXX>,$<CXX_COMPILER_ID:GNU,Clang,AppleClang>>:${_csk_gnu_warnings}>
    # No contraction, so every caller's bits are the same (src/knn.h), and no math errno: the
    # flags under which moved code keeps mr-sanders' bits.
    $<$<AND:$<COMPILE_LANGUAGE:C,CXX>,$<CXX_COMPILER_ID:GNU,Clang,AppleClang>>:-ffp-contract=off -fno-math-errno>
    # C4324 says that alignas padded a struct, which is what it is for (src/beam_bvh.h).
    $<$<AND:$<COMPILE_LANGUAGE:C,CXX>,$<CXX_COMPILER_ID:MSVC>>:/W4 /wd4324 /permissive- /fp:precise /utf-8>
    $<$<AND:$<COMPILE_LANGUAGE:C,CXX>,$<CXX_COMPILER_ID:MSVC>,$<BOOL:${CAUSTICSKIT_WARNINGS_AS_ERRORS}>>:/WX>
    # nvcc's own warnings include a host function called from host-device code.
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CUDA_COMPILER_ID:NVIDIA>,$<BOOL:${CAUSTICSKIT_WARNINGS_AS_ERRORS}>>:-Werror=all-warnings>)

if(CAUSTICSKIT_ENABLE_SANITIZERS)
    # C and C++ only: nvcc takes no -fsanitize.
    set(_csk_asan -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=undefined)
    target_compile_options(csk_options INTERFACE $<$<COMPILE_LANGUAGE:C,CXX>:${_csk_asan}>)
    target_link_options(csk_options INTERFACE -fsanitize=address,undefined)
endif()
if(CAUSTICSKIT_ENABLE_TSAN)
    set(_csk_tsan -fsanitize=thread -fno-omit-frame-pointer)
    target_compile_options(csk_options INTERFACE $<$<COMPILE_LANGUAGE:C,CXX>:${_csk_tsan}>)
    target_link_options(csk_options INTERFACE -fsanitize=thread)
endif()
if(CAUSTICSKIT_BUILD_FUZZERS)
    # libFuzzer's split (llvm.org/docs/LibFuzzer.html): coverage in everything built here,
    # the fuzzer's main in fuzz/'s targets alone. Configure fails where it does not link.
    include(CheckCXXSourceCompiles)
    include(CMakePushCheckState)
    cmake_push_check_state(RESET)
    set(CMAKE_REQUIRED_FLAGS -fsanitize=fuzzer)
    set(CMAKE_REQUIRED_LINK_OPTIONS -fsanitize=fuzzer)
    check_cxx_source_compiles([[
#include <fuzzer/FuzzedDataProvider.h>
extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    return FuzzedDataProvider(data, size).ConsumeBool();
}]] CSK_LIBFUZZER_LINKS)
    cmake_pop_check_state()
    if(NOT CSK_LIBFUZZER_LINKS)
        message(FATAL_ERROR "CAUSTICSKIT_BUILD_FUZZERS: ${CMAKE_CXX_COMPILER} does not link "
                            "-fsanitize=fuzzer with <fuzzer/FuzzedDataProvider.h> (clang's libFuzzer)")
    endif()
    target_compile_options(csk_options INTERFACE $<$<COMPILE_LANGUAGE:C,CXX>:-fsanitize=fuzzer-no-link>)
endif()
