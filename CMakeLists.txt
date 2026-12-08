cmake_minimum_required(VERSION 3.25)
project(CausticsKit VERSION 0.4.0 LANGUAGES C CXX)

set(_csk_top OFF)
if(PROJECT_IS_TOP_LEVEL)
    set(_csk_top ON)
endif()

option(CAUSTICSKIT_BUILD_TESTS      "Build the tests"                       ${_csk_top})
option(CAUSTICSKIT_BUILD_BENCHMARKS "Build the microbenchmarks"             OFF)
option(CAUSTICSKIT_BUILD_EXAMPLES   "Build cskref, the reference host"      ${_csk_top})
option(CAUSTICSKIT_BUILD_FUZZERS    "Build the libFuzzer targets (clang, with the tests)" OFF)
option(CAUSTICSKIT_INSTALL          "Generate the install rules"            ${_csk_top})
option(CAUSTICSKIT_ENABLE_BEAMS     "Photon beams on the CPU (Embree 4)"    ON)
option(CAUSTICSKIT_ENABLE_GPU       "The GPU runtime (CUDA 12+, OptiX 7.1+)" OFF)
option(CAUSTICSKIT_ISA_DISPATCH     "An x86-64-v3 object of the SIMD kernels, picked by CPU" ON)
option(CAUSTICSKIT_ENABLE_SANITIZERS "ASan and UBSan"                       OFF)
option(CAUSTICSKIT_ENABLE_TSAN      "ThreadSanitizer"                       OFF)
option(CAUSTICSKIT_WARNINGS_AS_ERRORS "Warnings are errors"                 OFF)
set(CAUSTICSKIT_TASKING "TBB" CACHE STRING
    "Default task backend: TBB, or HOST where the host always passes a dispatcher")
set_property(CACHE CAUSTICSKIT_TASKING PROPERTY STRINGS TBB HOST)
# Embree's and OIDN's mechanism: C symbols and the C++ namespace live in this
# namespace, so two builds can share a process.
set(CAUSTICSKIT_API_NAMESPACE "" CACHE STRING "Namespace for all exported symbols (empty: none)")
set(CAUSTICSKIT_LIBRARY_NAME "" CACHE STRING
    "Output name of the runtime library (empty: causticskit, or causticskit_<namespace>)")
set(CSK_LIBRARY_NAME "${CAUSTICSKIT_LIBRARY_NAME}")
if(NOT CSK_LIBRARY_NAME)
    set(CSK_LIBRARY_NAME causticskit)
    if(CAUSTICSKIT_API_NAMESPACE)
        set(CSK_LIBRARY_NAME "causticskit_${CAUSTICSKIT_API_NAMESPACE}")
    endif()
endif()

# mr-sanders' (cmake/Gpu.cmake): PTX only, which the driver compiles for the GPU it runs on.
set(CAUSTICSKIT_CUDA_ARCHITECTURES "75-virtual" CACHE STRING "CUDA_ARCHITECTURES of the GPU runtime")
set(CAUSTICSKIT_OPTIX_INCLUDE "" CACHE PATH
    "A host's OptiX headers (empty: the GPU runtime fetches NVIDIA/optix-dev v9.1.0, as mr-sanders does)")

if(NOT CAUSTICSKIT_TASKING MATCHES "^(TBB|HOST)$")
    message(FATAL_ERROR "CAUSTICSKIT_TASKING is TBB or HOST, got '${CAUSTICSKIT_TASKING}'")
endif()

# One directory for the runtime's DLL and the test executables, so Windows finds it.
if(_csk_top AND NOT CMAKE_RUNTIME_OUTPUT_DIRECTORY)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
endif()
if(_csk_top AND NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE RelWithDebInfo CACHE STRING "Build type" FORCE)
endif()

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(GNUInstallDirs)
include(CausticsKitOptions)
include(CausticsKitIsa)

# ---- dependencies: an embedding host's own targets where it has defined them by now
# (mr-sanders' static Embree at instance level 4, say, not the system's), their versions
# unchecked; one defined later is shadowed by this lookup's imported target
if(CAUSTICSKIT_TASKING STREQUAL "TBB" AND NOT TARGET TBB::tbb)
    find_package(TBB REQUIRED COMPONENTS tbb)
endif()
if(CAUSTICSKIT_ENABLE_BEAMS AND NOT TARGET embree)
    find_package(embree 4 REQUIRED)
endif()
# A TBB Embree's BVH builder takes the runtime's FP mode through oneTBB (src/beam_map.cpp), so
# a HOST runtime links it too where it is found. EMBREE_TASKING_SYSTEM is Embree's package's
# variable, or an in-tree Embree's cache entry: a host whose `embree` target comes from
# elsewhere sets it for this scope.
set(CSK_EMBREE_TBB OFF)
if(CAUSTICSKIT_TASKING STREQUAL "HOST" AND CAUSTICSKIT_ENABLE_BEAMS)
    if(EMBREE_TASKING_SYSTEM STREQUAL "TBB")
        if(NOT TARGET TBB::tbb)
            find_package(TBB QUIET COMPONENTS tbb)
        endif()
        if(TARGET TBB::tbb)
            set(CSK_EMBREE_TBB ON)
        endif()
    endif()
    message(STATUS "CausticsKit: EMBREE_TASKING_SYSTEM \"${EMBREE_TASKING_SYSTEM}\", "
                   "oneTBB for its BVH builder's FP mode: ${CSK_EMBREE_TBB}")
endif()
set(CSK_OPTIX_INCLUDE "${CAUSTICSKIT_OPTIX_INCLUDE}")
if(CAUSTICSKIT_ENABLE_GPU)
    enable_language(CUDA)
    find_package(CUDAToolkit 12 REQUIRED)
    # Every target here links the shared CUDA runtime, not CMake's static default, as
    # mr-sanders' optix target does (cmake/Gpu.cmake): one runtime, and so one last-error state,
    # for the library and its host. CUDA::cudart carries it to the host (src/CMakeLists.txt).
    set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
    if(NOT CSK_OPTIX_INCLUDE)
        # Headers only, never installed (PLAN.md 8): the commit mr-sanders' v9.1.0 tag names.
        include(FetchContent)
        FetchContent_Declare(csk_optix
            URL https://github.com/NVIDIA/optix-dev/archive/f1f6dd803f3159992d248178f6e09421c6eb8b6d.tar.gz
            URL_HASH SHA256=c36d6e52289138685dcce77befb8f966d2761c6840556f6a04945b01700c8ebc)
        FetchContent_MakeAvailable(csk_optix)
        set(CSK_OPTIX_INCLUDE "${csk_optix_SOURCE_DIR}/include")
    endif()
endif()

# ---- generated configuration
string(MAKE_C_IDENTIFIER "v${PROJECT_VERSION_MAJOR}_${PROJECT_VERSION_MINOR}" CSK_VERSION_NAMESPACE)
set(CSK_ENABLE_BEAMS_VALUE 0)
if(CAUSTICSKIT_ENABLE_BEAMS)
    set(CSK_ENABLE_BEAMS_VALUE 1)
endif()
set(CSK_ENABLE_GPU_VALUE 0)
if(CAUSTICSKIT_ENABLE_GPU)
    set(CSK_ENABLE_GPU_VALUE 1)
endif()
set(CSK_TASKING_TBB_VALUE 0)
if(CAUSTICSKIT_TASKING STREQUAL "TBB")
    set(CSK_TASKING_TBB_VALUE 1)
endif()
set(CSK_STATIC_DEFINE "/* shared runtime */")
set(BUILD_SHARED_LIBS_VALUE TRUE)
if(NOT BUILD_SHARED_LIBS)
    set(CSK_STATIC_DEFINE "#define CSK_STATIC_LIB")
    set(BUILD_SHARED_LIBS_VALUE FALSE)
endif()
set(CSK_API_NAMESPACE_DEFINE "/* no API namespace */")
if(CAUSTICSKIT_API_NAMESPACE)
    if(NOT CAUSTICSKIT_API_NAMESPACE MATCHES "^[A-Za-z_][A-Za-z0-9_]*$")
        message(FATAL_ERROR "CAUSTICSKIT_API_NAMESPACE must be a C++ identifier")
    endif()
    set(CSK_API_NAMESPACE_DEFINE "#define CAUSTICSKIT_API_NAMESPACE ${CAUSTICSKIT_API_NAMESPACE}")
endif()
set(_csk_gen "${CMAKE_CURRENT_BINARY_DIR}/include")
configure_file(include/causticskit/config.h.in "${_csk_gen}/causticskit/config.h" @ONLY)

# ---- core: header-only, C++17, host and device
add_library(causticskit_core INTERFACE)
add_library(CausticsKit::core ALIAS causticskit_core)
set_target_properties(causticskit_core PROPERTIES EXPORT_NAME core)
target_include_directories(causticskit_core INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${_csk_gen}>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_compile_features(causticskit_core INTERFACE cxx_std_17)

# ---- runtime: compiled, C ABI
add_subdirectory(src)

# ---- gpu: the runtime, CUDA's runtime and, in a build tree, the OptiX headers; an installed
# package's host brings its own (PLAN.md 8: never redistributed), as its OptiX programs need
set(_csk_targets causticskit_core causticskit)
if(CAUSTICSKIT_ENABLE_GPU)
    add_library(causticskit_gpu INTERFACE)
    add_library(CausticsKit::gpu ALIAS causticskit_gpu)
    set_target_properties(causticskit_gpu PROPERTIES EXPORT_NAME gpu)
    target_link_libraries(causticskit_gpu INTERFACE causticskit CUDA::cudart)
    target_include_directories(causticskit_gpu SYSTEM INTERFACE $<BUILD_INTERFACE:${CSK_OPTIX_INCLUDE}>)
    list(APPEND _csk_targets causticskit_gpu)
endif()

# ---- tests, benchmarks, examples
if(CAUSTICSKIT_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
    if(CAUSTICSKIT_BUILD_FUZZERS)
        add_subdirectory(fuzz)
    endif()
endif()
if(CAUSTICSKIT_BUILD_BENCHMARKS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/CMakeLists.txt")
    add_subdirectory(bench)
endif()
if(CAUSTICSKIT_BUILD_EXAMPLES AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/examples/CMakeLists.txt")
    add_subdirectory(examples)
endif()

# ---- install and package
if(CAUSTICSKIT_INSTALL)
    include(CMakePackageConfigHelpers)
    set(CSK_CMAKE_DIR "${CMAKE_INSTALL_LIBDIR}/cmake/CausticsKit")
    install(DIRECTORY include/causticskit DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
            PATTERN "*.in" EXCLUDE)
    install(FILES "${_csk_gen}/causticskit/config.h"
            DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/causticskit")
    install(TARGETS ${_csk_targets} EXPORT CausticsKitTargets
            ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
            LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
            RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
    install(EXPORT CausticsKitTargets NAMESPACE CausticsKit:: DESTINATION "${CSK_CMAKE_DIR}")
    configure_package_config_file(cmake/CausticsKitConfig.cmake.in
        "${CMAKE_CURRENT_BINARY_DIR}/CausticsKitConfig.cmake" INSTALL_DESTINATION "${CSK_CMAKE_DIR}")
    # Before 1.0 a minor version may break the ABI (SemVer 0.x), so only patches are
    # compatible; from 1.0, SameMajorVersion.
    write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/CausticsKitConfigVersion.cmake"
        COMPATIBILITY SameMinorVersion)
    install(FILES "${CMAKE_CURRENT_BINARY_DIR}/CausticsKitConfig.cmake"
                  "${CMAKE_CURRENT_BINARY_DIR}/CausticsKitConfigVersion.cmake"
            DESTINATION "${CSK_CMAKE_DIR}")
    install(FILES LICENSE-APACHE LICENSE-MIT NOTICE DESTINATION "${CMAKE_INSTALL_DATADIR}/doc/causticskit")
endif()
