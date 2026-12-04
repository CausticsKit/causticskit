# The core compiled for the device (core_cuda.cu), wherever a CUDA compiler works; compile
# only. nvcc by default; -DCMAKE_CUDA_COMPILER=clang++ checks clang CUDA (PLAN.md 6).
include(CheckLanguage)
check_language(CUDA)
if(NOT CMAKE_CUDA_COMPILER)
    message(STATUS "OpenCaustics: no CUDA compiler, so no device compile of the core or oc::optix")
    return()
endif()
enable_language(CUDA)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

add_library(oc_cuda_core OBJECT core_cuda.cu)
set(_oc_device_targets oc_cuda_core)
# The oc::optix bodies in entry programs (optix_programs.cu), where OptiX headers are known:
# OPENCAUSTICS_OPTIX_INCLUDE's, or the GPU runtime's. To PTX, as OptiX takes a module: ptxas
# knows no OptiX intrinsic.
if(OC_OPTIX_INCLUDE)
    add_library(oc_optix_programs OBJECT optix_programs.cu)
    set_target_properties(oc_optix_programs PROPERTIES CUDA_PTX_COMPILATION ON)
    list(APPEND _oc_device_targets oc_optix_programs)
    # Also to OptiX-IR under mr-sanders' module flags and C++20 (cmake/Gpu.cmake:92, 128-141),
    # as its modules will compile them. nvcc only; CUDA_OPTIX_COMPILATION is CMake 3.27's.
    if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA" AND CMAKE_VERSION VERSION_GREATER_EQUAL 3.27)
        add_library(oc_optix_programs_ir OBJECT optix_programs.cu)
        set_target_properties(oc_optix_programs_ir PROPERTIES
            CUDA_OPTIX_COMPILATION ON
            CUDA_ARCHITECTURES "${OPENCAUSTICS_CUDA_ARCHITECTURES}"
            POSITION_INDEPENDENT_CODE ON
            CUDA_STANDARD 20)
        target_compile_options(oc_optix_programs_ir PRIVATE
            --relocatable-device-code=true --expt-relaxed-constexpr
            --use_fast_math -lineinfo --Werror cross-execution-space-call
            -D_LIBCUDACXX_HAS_NO_INT128)
        list(APPEND _oc_device_targets oc_optix_programs_ir)
    else()
        message(STATUS "OpenCaustics: no OptiX-IR compile of the oc::optix programs, "
                       "which needs nvcc and CMake 3.27")
    endif()
else()
    message(STATUS "OpenCaustics: no OptiX headers, so no device compile of the oc::optix programs")
endif()

foreach(t IN LISTS _oc_device_targets)
    target_link_libraries(${t} PRIVATE opencaustics_core)
    if(NOT t STREQUAL "oc_cuda_core")
        target_include_directories(${t} SYSTEM PRIVATE "${OC_OPTIX_INCLUDE}")
    endif()
    if(OPENCAUSTICS_WARNINGS_AS_ERRORS)
        # nvcc's own warnings include a host function called from host-device code.
        target_compile_options(${t} PRIVATE
            $<$<CUDA_COMPILER_ID:NVIDIA>:-Werror=all-warnings>
            $<$<CUDA_COMPILER_ID:Clang>:-Wall -Wextra -Werror -Wno-unknown-cuda-version>)
    endif()
endforeach()
