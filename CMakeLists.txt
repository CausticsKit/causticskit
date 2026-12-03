cmake_minimum_required(VERSION 3.25)
project(OpenCaustics VERSION 0.2.0 LANGUAGES C CXX)

set(_oc_top OFF)
if(PROJECT_IS_TOP_LEVEL)
    set(_oc_top ON)
endif()

option(OPENCAUSTICS_BUILD_TESTS      "Build the tests"                       ${_oc_top})
option(OPENCAUSTICS_BUILD_BENCHMARKS "Build the microbenchmarks"             OFF)
option(OPENCAUSTICS_BUILD_EXAMPLES   "Build ocref, the reference host"       ${_oc_top})
option(OPENCAUSTICS_INSTALL          "Generate the install rules"            ${_oc_top})
option(OPENCAUSTICS_ENABLE_BEAMS     "Photon beams on the CPU (Embree 4)"    ON)
option(OPENCAUSTICS_ENABLE_SANITIZERS "ASan and UBSan"                       OFF)
option(OPENCAUSTICS_ENABLE_TSAN      "ThreadSanitizer"                       OFF)
option(OPENCAUSTICS_WARNINGS_AS_ERRORS "Warnings are errors"                 OFF)
set(OPENCAUSTICS_TASKING "TBB" CACHE STRING
    "Default task backend: TBB, or HOST where the host always passes a dispatcher")
set_property(CACHE OPENCAUSTICS_TASKING PROPERTY STRINGS TBB HOST)
# Embree's and OIDN's mechanism: C symbols and the C++ namespace live in this
# namespace, so two builds can share a process.
set(OPENCAUSTICS_API_NAMESPACE "" CACHE STRING "Namespace for all exported symbols (empty: none)")
set(OPENCAUSTICS_LIBRARY_NAME "" CACHE STRING
    "Output name of the runtime library (empty: opencaustics, or opencaustics_<namespace>)")
set(OC_LIBRARY_NAME "${OPENCAUSTICS_LIBRARY_NAME}")
if(NOT OC_LIBRARY_NAME)
    set(OC_LIBRARY_NAME opencaustics)
    if(OPENCAUSTICS_API_NAMESPACE)
        set(OC_LIBRARY_NAME "opencaustics_${OPENCAUSTICS_API_NAMESPACE}")
    endif()
endif()

if(NOT OPENCAUSTICS_TASKING MATCHES "^(TBB|HOST)$")
    message(FATAL_ERROR "OPENCAUSTICS_TASKING is TBB or HOST, got '${OPENCAUSTICS_TASKING}'")
endif()

# One directory for the runtime's DLL and the test executables, so Windows finds it.
if(_oc_top AND NOT CMAKE_RUNTIME_OUTPUT_DIRECTORY)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
endif()
if(_oc_top AND NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE RelWithDebInfo CACHE STRING "Build type" FORCE)
endif()

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(GNUInstallDirs)
include(OpenCausticsOptions)

# ---- dependencies: an embedding host's own targets where it has defined them by now
# (mr-sanders' static Embree at instance level 4, say, not the system's), their versions
# unchecked; one defined later is shadowed by this lookup's imported target
if(OPENCAUSTICS_TASKING STREQUAL "TBB" AND NOT TARGET TBB::tbb)
    find_package(TBB REQUIRED COMPONENTS tbb)
endif()
if(OPENCAUSTICS_ENABLE_BEAMS AND NOT TARGET embree)
    find_package(embree 4 REQUIRED)
endif()

# ---- generated configuration
string(MAKE_C_IDENTIFIER "v${PROJECT_VERSION_MAJOR}_${PROJECT_VERSION_MINOR}" OC_VERSION_NAMESPACE)
set(OC_ENABLE_BEAMS_VALUE 0)
if(OPENCAUSTICS_ENABLE_BEAMS)
    set(OC_ENABLE_BEAMS_VALUE 1)
endif()
set(OC_TASKING_TBB_VALUE 0)
if(OPENCAUSTICS_TASKING STREQUAL "TBB")
    set(OC_TASKING_TBB_VALUE 1)
endif()
set(OC_STATIC_DEFINE "/* shared runtime */")
set(BUILD_SHARED_LIBS_VALUE TRUE)
if(NOT BUILD_SHARED_LIBS)
    set(OC_STATIC_DEFINE "#define OC_STATIC_LIB")
    set(BUILD_SHARED_LIBS_VALUE FALSE)
endif()
set(OC_API_NAMESPACE_DEFINE "/* no API namespace */")
if(OPENCAUSTICS_API_NAMESPACE)
    if(NOT OPENCAUSTICS_API_NAMESPACE MATCHES "^[A-Za-z_][A-Za-z0-9_]*$")
        message(FATAL_ERROR "OPENCAUSTICS_API_NAMESPACE must be a C++ identifier")
    endif()
    set(OC_API_NAMESPACE_DEFINE "#define OPENCAUSTICS_API_NAMESPACE ${OPENCAUSTICS_API_NAMESPACE}")
endif()
set(_oc_gen "${CMAKE_CURRENT_BINARY_DIR}/include")
configure_file(include/opencaustics/config.h.in "${_oc_gen}/opencaustics/config.h" @ONLY)

# ---- core: header-only, C++17, host and device
add_library(opencaustics_core INTERFACE)
add_library(OpenCaustics::core ALIAS opencaustics_core)
set_target_properties(opencaustics_core PROPERTIES EXPORT_NAME core)
target_include_directories(opencaustics_core INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${_oc_gen}>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_compile_features(opencaustics_core INTERFACE cxx_std_17)

# ---- runtime: compiled, C ABI
add_subdirectory(src)

# ---- tests, benchmarks, examples
if(OPENCAUSTICS_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
if(OPENCAUSTICS_BUILD_BENCHMARKS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/CMakeLists.txt")
    add_subdirectory(bench)
endif()
if(OPENCAUSTICS_BUILD_EXAMPLES AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/examples/CMakeLists.txt")
    add_subdirectory(examples)
endif()

# ---- install and package
if(OPENCAUSTICS_INSTALL)
    include(CMakePackageConfigHelpers)
    set(OC_CMAKE_DIR "${CMAKE_INSTALL_LIBDIR}/cmake/OpenCaustics")
    install(DIRECTORY include/opencaustics DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
            PATTERN "*.in" EXCLUDE)
    install(FILES "${_oc_gen}/opencaustics/config.h"
            DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/opencaustics")
    install(TARGETS opencaustics_core opencaustics EXPORT OpenCausticsTargets
            ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
            LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
            RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
    install(EXPORT OpenCausticsTargets NAMESPACE OpenCaustics:: DESTINATION "${OC_CMAKE_DIR}")
    configure_package_config_file(cmake/OpenCausticsConfig.cmake.in
        "${CMAKE_CURRENT_BINARY_DIR}/OpenCausticsConfig.cmake" INSTALL_DESTINATION "${OC_CMAKE_DIR}")
    # Before 1.0 a minor version may break the ABI (SemVer 0.x), so only patches are
    # compatible; from 1.0, SameMajorVersion.
    write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/OpenCausticsConfigVersion.cmake"
        COMPATIBILITY SameMinorVersion)
    install(FILES "${CMAKE_CURRENT_BINARY_DIR}/OpenCausticsConfig.cmake"
                  "${CMAKE_CURRENT_BINARY_DIR}/OpenCausticsConfigVersion.cmake"
            DESTINATION "${OC_CMAKE_DIR}")
    install(FILES LICENSE-APACHE LICENSE-MIT NOTICE DESTINATION "${CMAKE_INSTALL_DATADIR}/doc/opencaustics")
endif()
