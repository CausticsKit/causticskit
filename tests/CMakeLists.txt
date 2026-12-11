include(FetchContent)
FetchContent_Declare(googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
    URL_HASH SHA256=7b42b4d6ed48810c5362c265a17faebe90dc2373c885e5216439d37927f02926
    FIND_PACKAGE_ARGS NAMES GTest GLOBAL)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)
include(GoogleTest)

add_executable(csk_tests
    test_core.cpp
    test_cull.cpp
    test_device.cpp
    test_guide.cpp
    test_pass.cpp
    test_pass_map.cpp
    test_windows.cpp)
if(CAUSTICSKIT_ENABLE_BEAMS)
    target_sources(csk_tests PRIVATE test_beams.cpp)
    target_link_libraries(csk_tests PRIVATE embree) # a host RTCDevice and the MRS reference
    if(TARGET TBB::tbb)
        target_link_libraries(csk_tests PRIVATE TBB::tbb) # Embree's thread cap
    endif()
endif()
# The public headers in a host without aligned new, where GCC leaves
# __STDCPP_DEFAULT_NEW_ALIGNMENT__ undefined (test_windows.cpp).
set_source_files_properties(test_windows.cpp PROPERTIES
    COMPILE_OPTIONS $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-fno-aligned-new>)
# Verbatim mr-sanders code the parity tests compare against (tests/mrs/).
target_include_directories(csk_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_features(csk_tests PRIVATE cxx_std_20)
target_link_libraries(csk_tests PRIVATE CausticsKit::runtime GTest::gtest_main csk_options)
gtest_discover_tests(csk_tests DISCOVERY_MODE PRE_TEST)

# The core compiled for the device, where a CUDA compiler is found.
add_subdirectory(cuda)
if(CAUSTICSKIT_ENABLE_GPU)
    add_subdirectory(gpu)
endif()

# The runtime's internals, reachable only when it is linked statically.
get_target_property(_csk_type causticskit TYPE)
if(_csk_type STREQUAL "STATIC_LIBRARY")
    set(_csk_internal internal pass)
    if(CAUSTICSKIT_ENABLE_BEAMS)
        list(APPEND _csk_internal beams)
    endif()
    if(NOT CAUSTICSKIT_ENABLE_SANITIZERS AND NOT CAUSTICSKIT_ENABLE_TSAN)
        list(APPEND _csk_internal fault) # replaces operator new, as the sanitizers do
    endif()
    foreach(t IN LISTS _csk_internal)
        add_executable(csk_${t}_tests test_${t}.cpp)
        target_compile_features(csk_${t}_tests PRIVATE cxx_std_20)
        target_include_directories(csk_${t}_tests PRIVATE "${PROJECT_SOURCE_DIR}/src")
        target_compile_definitions(csk_${t}_tests PRIVATE CSK_TEST_INTERNAL=1)
        target_link_libraries(csk_${t}_tests PRIVATE CausticsKit::runtime GTest::gtest_main csk_options)
        if(TARGET TBB::tbb)
            target_link_libraries(csk_${t}_tests PRIVATE TBB::tbb)
        endif()
        gtest_discover_tests(csk_${t}_tests DISCOVERY_MODE PRE_TEST)
    endforeach()
    if(TARGET csk_fault_tests AND CAUSTICSKIT_ENABLE_BEAMS)
        target_link_libraries(csk_fault_tests PRIVATE embree) # a host RTCDevice
    endif()
endif()

# Install the library in several configurations and build hosts against each
# (tests/consumer/run.cmake). Lists pass as '|'-joined strings.
string(REPLACE ";" "|" _csk_prefix_path "${CMAKE_PREFIX_PATH}")
set(_csk_dll_dirs "")
if(WIN32)   # the dependencies' DLLs, for running the hosts
    foreach(t TBB::tbb embree)
        if(TARGET ${t})
            string(APPEND _csk_dll_dirs "$<TARGET_FILE_DIR:${t}>|")
        endif()
    endforeach()
endif()
add_test(NAME consumer
    COMMAND "${CMAKE_COMMAND}"
        "-DCSK_SOURCE=${PROJECT_SOURCE_DIR}"
        "-DCSK_WORK=${CMAKE_CURRENT_BINARY_DIR}/consumer"
        "-DCSK_CONFIG=$<CONFIG>"
        "-DCSK_GENERATOR=${CMAKE_GENERATOR}"
        "-DCSK_PLATFORM=${CMAKE_GENERATOR_PLATFORM}"
        "-DCSK_TOOLSET=${CMAKE_GENERATOR_TOOLSET}"
        "-DCSK_C_COMPILER=${CMAKE_C_COMPILER}"
        "-DCSK_CXX_COMPILER=${CMAKE_CXX_COMPILER}"
        "-DCSK_PREFIX_PATH=${_csk_prefix_path}"
        "-DCSK_DLL_DIRS=${_csk_dll_dirs}"
        "-DCSK_TOOLCHAIN=${CMAKE_TOOLCHAIN_FILE}"
        "-DCSK_TASKING=${CAUSTICSKIT_TASKING}"
        "-DCSK_BEAMS=$<BOOL:${CAUSTICSKIT_ENABLE_BEAMS}>"
        "-DCSK_TBB_DIR=${TBB_DIR}"
        "-DCSK_EMBREE_DIR=${embree_DIR}"
        "-DCSK_GPU=$<BOOL:${CAUSTICSKIT_ENABLE_GPU}>"
        "-DCSK_CUDA_COMPILER=${CMAKE_CUDA_COMPILER}"
        "-DCSK_CUDA_HOST_COMPILER=${CMAKE_CUDA_HOST_COMPILER}"
        "-DCSK_CUDA_BIN=${CUDAToolkit_BIN_DIR}"
        "-DCSK_CUDA_MAJOR=${CUDAToolkit_VERSION_MAJOR}"
        "-DCSK_OPTIX_INCLUDE=${CSK_OPTIX_INCLUDE}"
        "-DCSK_NM=${CMAKE_NM}"
        "-DCSK_READELF=${CMAKE_READELF}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/consumer/run.cmake")
set(_csk_labels consumer)
if(CAUSTICSKIT_ENABLE_GPU)
    # Its hosts make a GPU device on CUDA device 0. Without a GPU, its packaging checks run as
    # CSK_CONSUMER_NO_CUDA_DEVICE=1 ctest -L consumer (run.cmake).
    list(APPEND _csk_labels gpu)
endif()
set_tests_properties(consumer PROPERTIES LABELS "${_csk_labels}" TIMEOUT 1800)
