# The core compiled for the device (core_cuda.cu), wherever a CUDA compiler works; compile
# only. nvcc by default; -DCMAKE_CUDA_COMPILER=clang++ checks clang CUDA (PLAN.md 6).
include(CheckLanguage)
check_language(CUDA)
if(NOT CMAKE_CUDA_COMPILER)
    message(STATUS "CausticsKit: no CUDA compiler, so no device compile of the core or csk::optix")
    return()
endif()
enable_language(CUDA)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

add_library(csk_cuda_core OBJECT core_cuda.cu)
set(_csk_device_targets csk_cuda_core)
# The csk::optix bodies in entry programs (optix_programs.cu), where OptiX headers are known:
# CAUSTICSKIT_OPTIX_INCLUDE's, or the GPU runtime's. To PTX, as OptiX takes a module: ptxas
# knows no OptiX intrinsic.
if(CSK_OPTIX_INCLUDE)
    add_library(csk_optix_programs OBJECT optix_programs.cu)
    set_target_properties(csk_optix_programs PROPERTIES CUDA_PTX_COMPILATION ON)
    list(APPEND _csk_device_targets csk_optix_programs)
    # Also to OptiX-IR, as mr-sanders' modules will compile them. nvcc only;
    # CUDA_OPTIX_COMPILATION is CMake 3.27's.
    if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA" AND CMAKE_VERSION VERSION_GREATER_EQUAL 3.27)
        # csk_optix_ir(<target> <source> [<flag>...]): <source> to an OptiX-IR module under
        # mr-sanders' module flags and C++20 (cmake/Gpu.cmake:92, 128-141), the flags given
        # replacing its --use_fast_math. tests/gpu's pipelines load such modules too.
        function(csk_optix_ir target source)
            set(math ${ARGN})
            if(NOT math)
                set(math --use_fast_math)
            endif()
            add_library(${target} OBJECT ${source})
            set_target_properties(${target} PROPERTIES
                CUDA_OPTIX_COMPILATION ON
                CUDA_ARCHITECTURES "${CAUSTICSKIT_CUDA_ARCHITECTURES}"
                POSITION_INDEPENDENT_CODE ON
                CUDA_STANDARD 20)
            target_compile_options(${target} PRIVATE
                --relocatable-device-code=true --expt-relaxed-constexpr ${math} -lineinfo
                --Werror cross-execution-space-call -D_LIBCUDACXX_HAS_NO_INT128
                $<$<BOOL:${CAUSTICSKIT_WARNINGS_AS_ERRORS}>:-Werror=all-warnings>)
            target_link_libraries(${target} PRIVATE causticskit_core)
            target_include_directories(${target} SYSTEM PRIVATE "${CSK_OPTIX_INCLUDE}")
        endfunction()
        csk_optix_ir(csk_optix_programs_ir optix_programs.cu)
    else()
        message(STATUS "CausticsKit: no OptiX-IR compile of the csk::optix programs, "
                       "which needs nvcc and CMake 3.27")
    endif()
else()
    message(STATUS "CausticsKit: no OptiX headers, so no device compile of the csk::optix programs")
endif()

foreach(t IN LISTS _csk_device_targets)
    target_link_libraries(${t} PRIVATE causticskit_core)
    if(NOT t STREQUAL "csk_cuda_core")
        target_include_directories(${t} SYSTEM PRIVATE "${CSK_OPTIX_INCLUDE}")
    endif()
    if(CAUSTICSKIT_WARNINGS_AS_ERRORS)
        # nvcc's own warnings include a host function called from host-device code.
        target_compile_options(${t} PRIVATE
            $<$<CUDA_COMPILER_ID:NVIDIA>:-Werror=all-warnings>
            $<$<CUDA_COMPILER_ID:Clang>:-Wall -Wextra -Werror -Wno-unknown-cuda-version>)
    endif()
endforeach()
