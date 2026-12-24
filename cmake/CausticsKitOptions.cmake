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
    # No contraction, so all callers get the same bits (src/knn.h); no math errno, so sqrt is one
    # instruction.
    $<$<AND:$<COMPILE_LANGUAGE:C,CXX>,$<CXX_COMPILER_ID:GNU,Clang,AppleClang>>:-ffp-contract=off -fno-math-errno>
    # C4324 says that alignas padded a struct, which is what it is for (src/beam_bvh.h).
    $<$<AND:$<COMPILE_LANGUAGE:C,CXX>,$<CXX_COMPILER_ID:MSVC>>:/W4 /wd4324 /permissive- /fp:precise /utf-8>
    $<$<AND:$<COMPILE_LANGUAGE:C,CXX>,$<CXX_COMPILER_ID:MSVC>,$<BOOL:${CAUSTICSKIT_WARNINGS_AS_ERRORS}>>:/WX>
    # Visual Studio's CUDA integration passes the /W4 of the C++ files to the host compile of a
    # .cu, where CUB's padded temporary storage raises C4324 too.
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CUDA_COMPILER_ID:NVIDIA>,$<CXX_COMPILER_ID:MSVC>>:-Xcompiler=/wd4324>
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
