# google-benchmark (Apache-2.0): an installed 1.x of at least 1.8, else this pinned release.
# 1.8 is the first that takes std::string names and parses --benchmark_min_time=0.5s.
include(FetchContent)
FetchContent_Declare(benchmark
    URL https://github.com/google/benchmark/archive/refs/tags/v1.10.0.tar.gz
    URL_HASH SHA256=acc5c7c0fbed855c4aaa2d7c3c36fb82b0c15c28f4e151e3f679c2fc0aa404af
    SYSTEM
    FIND_PACKAGE_ARGS 1.8)
set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
set(BENCHMARK_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
set(BENCHMARK_ENABLE_WERROR OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(benchmark)

# nanoflann (BSD-2-Clause), a baseline written against 2.1.1: an installed one of at least that,
# else that release. One header, so SOURCE_SUBDIR is include/, which has no CMakeLists.txt to run.
FetchContent_Declare(nanoflann
    URL https://github.com/jlblancoc/nanoflann/archive/refs/tags/2.1.1.tar.gz
    URL_HASH SHA256=f4e2a6a7ec7d5deb216523247261f996dbd2257950ae518fc52ff65604a9d77d
    SOURCE_SUBDIR include
    FIND_PACKAGE_ARGS 2.1.1)
FetchContent_MakeAvailable(nanoflann)
if(NOT TARGET nanoflann::nanoflann)
    add_library(nanoflann::nanoflann INTERFACE IMPORTED)
    target_include_directories(nanoflann::nanoflann INTERFACE "${nanoflann_SOURCE_DIR}/include")
endif()

add_executable(csk_bench photon_map.cpp sppm.cpp guide.cpp)
if(CAUSTICSKIT_ENABLE_BEAMS)   # the Embree baseline uses the library's Embree
    target_sources(csk_bench PRIVATE beams.cpp)
    target_link_libraries(csk_bench PRIVATE embree)
endif()
target_compile_features(csk_bench PRIVATE cxx_std_20)
if(WIN32)   # the CRT deprecates getenv
    target_compile_definitions(csk_bench PRIVATE _CRT_SECURE_NO_WARNINGS)
endif()
if(NOT TARGET TBB::tbb)   # the benchmarks' own threads, whatever CAUSTICSKIT_TASKING is
    find_package(TBB REQUIRED COMPONENTS tbb)
endif()
target_link_libraries(csk_bench PRIVATE
    CausticsKit::runtime benchmark::benchmark_main nanoflann::nanoflann TBB::tbb csk_options)

if(CAUSTICSKIT_ENABLE_GPU)
    # cuBQL (Apache-2.0), the GPU baseline: headers only, at a pinned commit. SOURCE_SUBDIR points
    # at cuBQL/math, which has no CMakeLists.txt to run.
    set(_csk_cubql 02890f880bf2dadbcd91c4950ff4da1998a79c52)
    FetchContent_Declare(cubql
        URL https://github.com/NVIDIA/cuBQL/archive/${_csk_cubql}.tar.gz
        URL_HASH SHA256=6d0214921bd6691a6b98016d5023de732319e677cc255af1b1afb18a945e9389
        SOURCE_SUBDIR cuBQL/math)
    FetchContent_MakeAvailable(cubql)
    add_executable(csk_gpu_bench gpu.cu)
    set_target_properties(csk_gpu_bench PROPERTIES
        CUDA_ARCHITECTURES "${CAUSTICSKIT_CUDA_ARCHITECTURES}" CUDA_STANDARD 20 CXX_STANDARD 20)
    target_compile_definitions(csk_gpu_bench PRIVATE CSK_BENCH_CUBQL="${_csk_cubql}")
    if(WIN32)   # optix_stubs.h includes <windows.h>, whose min and max are macros
        target_compile_definitions(csk_gpu_bench PRIVATE NOMINMAX)
    endif()
    target_include_directories(csk_gpu_bench SYSTEM PRIVATE "${cubql_SOURCE_DIR}")
    target_link_libraries(csk_gpu_bench PRIVATE
        CausticsKit::gpu ${CMAKE_DL_LIBS} benchmark::benchmark_main csk_options)
endif()
