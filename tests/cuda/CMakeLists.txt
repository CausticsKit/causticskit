# The core compiled for the device (core_cuda.cu), wherever a CUDA compiler works; compile
# only. nvcc by default; -DCMAKE_CUDA_COMPILER=clang++ checks clang CUDA (PLAN.md 6).
include(CheckLanguage)
check_language(CUDA)
if(NOT CMAKE_CUDA_COMPILER)
    message(STATUS "OpenCaustics: no CUDA compiler, so no device compile of the core")
    return()
endif()
enable_language(CUDA)

add_library(oc_cuda_core OBJECT core_cuda.cu)
target_link_libraries(oc_cuda_core PRIVATE opencaustics_core)
set_target_properties(oc_cuda_core PROPERTIES
    CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CUDA_EXTENSIONS OFF)
if(OPENCAUSTICS_WARNINGS_AS_ERRORS)
    # nvcc's own warnings include a host function called from host-device code.
    target_compile_options(oc_cuda_core PRIVATE
        $<$<CUDA_COMPILER_ID:NVIDIA>:-Werror=all-warnings>
        $<$<CUDA_COMPILER_ID:Clang>:-Wall -Wextra -Werror -Wno-unknown-cuda-version>)
endif()
