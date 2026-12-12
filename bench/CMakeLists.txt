# google-benchmark (Apache-2.0): an installed 1.x of at least 1.8, else this pinned release.
# 1.8 is the first whose RegisterBenchmark and SkipWithError take std::string, and that
# parses --benchmark_min_time=0.5s.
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

add_executable(csk_bench photon_map.cpp guide.cpp gather_ray.cpp)
if(CAUSTICSKIT_ENABLE_BEAMS)
    target_sources(csk_bench PRIVATE beams.cpp)
endif()
target_compile_features(csk_bench PRIVATE cxx_std_20)
if(WIN32)   # the CRT deprecates getenv
    target_compile_definitions(csk_bench PRIVATE _CRT_SECURE_NO_WARNINGS)
endif()
target_link_libraries(csk_bench PRIVATE CausticsKit::runtime benchmark::benchmark_main csk_options)
