include(FetchContent)
FetchContent_Declare(googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
    URL_HASH SHA256=7b42b4d6ed48810c5362c265a17faebe90dc2373c885e5216439d37927f02926
    FIND_PACKAGE_ARGS NAMES GTest GLOBAL)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)
include(GoogleTest)

add_executable(oc_tests
    test_core.cpp
    test_cull.cpp
    test_device.cpp
    test_guide.cpp
    test_pass.cpp
    test_pass_map.cpp
    test_windows.cpp)
if(OPENCAUSTICS_ENABLE_BEAMS)
    target_sources(oc_tests PRIVATE test_beams.cpp)
    target_link_libraries(oc_tests PRIVATE embree) # a host RTCDevice and the MRS reference
    if(TARGET TBB::tbb)
        target_link_libraries(oc_tests PRIVATE TBB::tbb) # Embree's thread cap
    endif()
endif()
# The public headers in a host without aligned new, where GCC leaves
# __STDCPP_DEFAULT_NEW_ALIGNMENT__ undefined (test_windows.cpp).
set_source_files_properties(test_windows.cpp PROPERTIES
    COMPILE_OPTIONS $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-fno-aligned-new>)
# Verbatim mr-sanders code the parity tests compare against (tests/mrs/).
target_include_directories(oc_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_features(oc_tests PRIVATE cxx_std_20)
target_link_libraries(oc_tests PRIVATE OpenCaustics::runtime GTest::gtest_main oc_options)
gtest_discover_tests(oc_tests DISCOVERY_MODE PRE_TEST)

# The core compiled for the device, where a CUDA compiler is found.
add_subdirectory(cuda)
if(OPENCAUSTICS_ENABLE_GPU)
    add_subdirectory(gpu)
endif()

# The runtime's internals, reachable only when it is linked statically.
get_target_property(_oc_type opencaustics TYPE)
if(_oc_type STREQUAL "STATIC_LIBRARY")
    set(_oc_internal internal pass)
    if(NOT OPENCAUSTICS_ENABLE_SANITIZERS AND NOT OPENCAUSTICS_ENABLE_TSAN)
        list(APPEND _oc_internal fault) # replaces operator new, as the sanitizers do
    endif()
    foreach(t IN LISTS _oc_internal)
        add_executable(oc_${t}_tests test_${t}.cpp)
        target_compile_features(oc_${t}_tests PRIVATE cxx_std_20)
        target_include_directories(oc_${t}_tests PRIVATE "${PROJECT_SOURCE_DIR}/src")
        target_compile_definitions(oc_${t}_tests PRIVATE OC_TEST_INTERNAL=1)
        target_link_libraries(oc_${t}_tests PRIVATE OpenCaustics::runtime GTest::gtest_main oc_options)
        if(TARGET TBB::tbb)
            target_link_libraries(oc_${t}_tests PRIVATE TBB::tbb)
        endif()
        gtest_discover_tests(oc_${t}_tests DISCOVERY_MODE PRE_TEST)
    endforeach()
    if(TARGET oc_fault_tests AND OPENCAUSTICS_ENABLE_BEAMS)
        target_link_libraries(oc_fault_tests PRIVATE embree) # a host RTCDevice
    endif()
endif()

# Install the library in several configurations and build hosts against each
# (tests/consumer/run.cmake). Lists pass as '|'-joined strings.
string(REPLACE ";" "|" _oc_prefix_path "${CMAKE_PREFIX_PATH}")
set(_oc_dll_dirs "")
if(WIN32)   # the dependencies' DLLs, for running the hosts
    foreach(t TBB::tbb embree)
        if(TARGET ${t})
            string(APPEND _oc_dll_dirs "$<TARGET_FILE_DIR:${t}>|")
        endif()
    endforeach()
endif()
add_test(NAME consumer
    COMMAND "${CMAKE_COMMAND}"
        "-DOC_SOURCE=${PROJECT_SOURCE_DIR}"
        "-DOC_WORK=${CMAKE_CURRENT_BINARY_DIR}/consumer"
        "-DOC_CONFIG=$<CONFIG>"
        "-DOC_GENERATOR=${CMAKE_GENERATOR}"
        "-DOC_PLATFORM=${CMAKE_GENERATOR_PLATFORM}"
        "-DOC_TOOLSET=${CMAKE_GENERATOR_TOOLSET}"
        "-DOC_C_COMPILER=${CMAKE_C_COMPILER}"
        "-DOC_CXX_COMPILER=${CMAKE_CXX_COMPILER}"
        "-DOC_PREFIX_PATH=${_oc_prefix_path}"
        "-DOC_DLL_DIRS=${_oc_dll_dirs}"
        "-DOC_TOOLCHAIN=${CMAKE_TOOLCHAIN_FILE}"
        "-DOC_TASKING=${OPENCAUSTICS_TASKING}"
        "-DOC_BEAMS=$<BOOL:${OPENCAUSTICS_ENABLE_BEAMS}>"
        "-DOC_TBB_DIR=${TBB_DIR}"
        "-DOC_EMBREE_DIR=${embree_DIR}"
        "-DOC_GPU=$<BOOL:${OPENCAUSTICS_ENABLE_GPU}>"
        "-DOC_CUDA_COMPILER=${CMAKE_CUDA_COMPILER}"
        "-DOC_CUDA_HOST_COMPILER=${CMAKE_CUDA_HOST_COMPILER}"
        "-DOC_CUDA_BIN=${CUDAToolkit_BIN_DIR}"
        "-DOC_CUDA_MAJOR=${CUDAToolkit_VERSION_MAJOR}"
        "-DOC_OPTIX_INCLUDE=${OC_OPTIX_INCLUDE}"
        "-DOC_NM=${CMAKE_NM}"
        "-DOC_READELF=${CMAKE_READELF}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/consumer/run.cmake")
set(_oc_labels consumer)
if(OPENCAUSTICS_ENABLE_GPU)
    # Its hosts make a GPU device on CUDA device 0. Without a GPU, its packaging checks run as
    # OC_CONSUMER_NO_CUDA_DEVICE=1 ctest -L consumer (run.cmake).
    list(APPEND _oc_labels gpu)
endif()
set_tests_properties(consumer PROPERTIES LABELS "${_oc_labels}" TIMEOUT 1800)
