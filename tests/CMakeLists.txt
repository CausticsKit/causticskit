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
    test_spectral.cpp
    test_windows.cpp)
if(CAUSTICSKIT_ENABLE_BEAMS)
    target_sources(csk_tests PRIVATE test_beams.cpp)
    target_link_libraries(csk_tests PRIVATE embree) # a host RTCDevice
    if(TARGET TBB::tbb)
        target_link_libraries(csk_tests PRIVATE TBB::tbb) # Embree's thread cap
    endif()
endif()
# test_windows.cpp checks the public headers in a host without aligned new, where GCC leaves
# __STDCPP_DEFAULT_NEW_ALIGNMENT__ undefined.
set_source_files_properties(test_windows.cpp PROPERTIES
    COMPILE_OPTIONS $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-fno-aligned-new>)
target_compile_features(csk_tests PRIVATE cxx_std_20)
target_link_libraries(csk_tests PRIVATE CausticsKit::runtime GTest::gtest_main csk_options)
gtest_discover_tests(csk_tests DISCOVERY_MODE PRE_TEST)

# Compiles the core for the device (core_cuda.cu) wherever a CUDA compiler works; compile only.
# nvcc by default; -DCMAKE_CUDA_COMPILER=clang++ checks clang CUDA.
include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)

    add_library(csk_cuda_core OBJECT core_cuda.cu)
    set(_csk_device_targets csk_cuda_core)
    # Compiles the csk::optix bodies in entry programs (optix_programs.cu) where OptiX headers are
    # known. To PTX, as OptiX takes a module: ptxas knows no OptiX intrinsic.
    if(CSK_OPTIX_INCLUDE)
        add_library(csk_optix_programs OBJECT optix_programs.cu)
        set_target_properties(csk_optix_programs PROPERTIES CUDA_PTX_COMPILATION ON)
        list(APPEND _csk_device_targets csk_optix_programs)
        # Also to OptiX-IR, as a host's modules may compile them. Needs nvcc, and CMake 3.27 for
        # CUDA_OPTIX_COMPILATION.
        if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA" AND CMAKE_VERSION VERSION_GREATER_EQUAL 3.27)
            # csk_optix_ir(<target> <source> [<flag>...]) compiles <source> to an OptiX-IR module in
            # C++20. Flags, if given, replace --use_fast_math. The OptiX tests load such modules.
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
            # csk_optix_ptx(<target> <source> [<flag>...]): the same to a PTX module, which OptiX
            # compiles by another route.
            function(csk_optix_ptx target source)
                set(math ${ARGN})
                if(NOT math)
                    set(math --use_fast_math)
                endif()
                add_library(${target} OBJECT ${source})
                set_target_properties(${target} PROPERTIES
                    CUDA_PTX_COMPILATION ON
                    CUDA_ARCHITECTURES "${CAUSTICSKIT_CUDA_ARCHITECTURES}"
                    CUDA_STANDARD 20)
                target_compile_options(${target} PRIVATE
                    --expt-relaxed-constexpr ${math} -lineinfo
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
        set_target_properties(${t} PROPERTIES
            CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CUDA_EXTENSIONS OFF)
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
else()
    message(STATUS "CausticsKit: no CUDA compiler, so no device compile of the core or csk::optix")
endif()

if(CAUSTICSKIT_ENABLE_GPU)
    # The GPU runtime on a CUDA device (label gpu); each test skips where the process sees none. The
    # tests are an OptiX host: they define its function table and load it (optix_stubs.h, dlopen).
    set(_csk_env)
    if(CAUSTICSKIT_ENABLE_SANITIZERS)
        # CUDA initializes under ASan only with the shadow gap unprotected: without it every test
        # would skip.
        set(_csk_env ENVIRONMENT_MODIFICATION "ASAN_OPTIONS=string_append::protect_shadow_gap=0")
    endif()
    # optix_stubs.h includes <windows.h>, whose min and max are macros; the CRT deprecates getenv.
    set(_csk_win_defs)
    if(WIN32)
        set(_csk_win_defs NOMINMAX _CRT_SECURE_NO_WARNINGS)
    endif()
    set(_csk_tests csk_gpu_tests csk_gpu_fault_tests)
    add_executable(csk_gpu_tests test_gpu_beams.cpp test_gpu_cull.cpp test_gpu_device.cpp
                                 test_gpu_deposits.cpp test_gpu_guide.cpp test_gpu_maps.cpp
                                 gpu_credit.cu gpu_cull.cu gpu_deposit.cu gpu_lookup.cu
                                 gpu_ray.cu gpu_spectral.cu)
    # The plain kernels of the spectral lookups and ray pairs use the CPU's arithmetic (no FMA).
    set_source_files_properties(gpu_ray.cu gpu_spectral.cu PROPERTIES COMPILE_OPTIONS
        "$<IF:$<CUDA_COMPILER_ID:NVIDIA>,-fmad=false,-ffp-contract=off>")
    # A process of its own: a sticky fault ends CUDA in its process (test_gpu_fault.cpp).
    add_executable(csk_gpu_fault_tests test_gpu_fault.cpp gpu_fault.cu)
    # C++ at the public headers' standard, whatever the compiler's default.
    set_target_properties(csk_gpu_tests csk_gpu_fault_tests PROPERTIES
        CUDA_ARCHITECTURES "${CAUSTICSKIT_CUDA_ARCHITECTURES}" CXX_STANDARD 17 CXX_EXTENSIONS OFF)
    # The device's internals, reachable only when the runtime is linked statically.
    get_target_property(_csk_type causticskit TYPE)
    if(_csk_type STREQUAL "STATIC_LIBRARY")
        add_executable(csk_gpu_internal_tests test_gpu_internal.cpp)
        target_compile_features(csk_gpu_internal_tests PRIVATE cxx_std_20)
        target_include_directories(csk_gpu_internal_tests PRIVATE "${PROJECT_SOURCE_DIR}/src")
        if(TARGET TBB::tbb)
            target_link_libraries(csk_gpu_internal_tests PRIVATE TBB::tbb)
        endif()
        list(APPEND _csk_tests csk_gpu_internal_tests)
    endif()
    foreach(t IN LISTS _csk_tests)
        target_link_libraries(${t} PRIVATE CausticsKit::gpu CUDA::cuda_driver ${CMAKE_DL_LIBS}
                                           GTest::gtest_main csk_options)
        target_compile_definitions(${t} PRIVATE ${_csk_win_defs})
        gtest_discover_tests(${t} DISCOVERY_MODE PRE_TEST PROPERTIES LABELS gpu ${_csk_env})
    endforeach()

    # OptiX pipeline tests over OptiX-IR modules (optix_harness.h), where csk_optix_ir exists.
    # Modules build under --use_fast_math (_fast) or under the CPU's IEEE arithmetic, -fmad=false
    # (_ieee). Each test runs at OptiX's default optimization level, at level 0 (.O0) and in
    # validation mode (.validation). Tests that build both levels themselves skip .O0.
    if(COMMAND csk_optix_ir)
        add_executable(csk_optix_tests optix_harness.cpp test_optix.cpp test_optix_guide.cpp
                                       test_optix_pick.cpp tree_walk_kernel.cu gpu_deposit.cu)
        set_target_properties(csk_optix_tests PROPERTIES
            CUDA_ARCHITECTURES "${CAUSTICSKIT_CUDA_ARCHITECTURES}")
        target_compile_features(csk_optix_tests PRIVATE cxx_std_20)
        target_compile_definitions(csk_optix_tests PRIVATE ${_csk_win_defs})
        # The tree walk's plain kernel uses the CPU's arithmetic (no FMA).
        set_source_files_properties(tree_walk_kernel.cu PROPERTIES COMPILE_OPTIONS -fmad=false)
        foreach(ir link_raygen_fast link_hit_fast link_raygen_ieee link_hit_ieee beam_ieee
                   klist_ieee guide_fast guide_ieee pick_ieee tree_walk_fast tree_walk_ieee
                   fixed_sum_fast fixed_sum_ieee)
            string(REGEX REPLACE "_(fast|ieee)$" "" source ${ir})
            set(math)
            if(ir MATCHES "_ieee$")
                set(math -fmad=false)
            endif()
            csk_optix_ir(csk_optix_${ir} optix_${source}.cu ${math})
            add_dependencies(csk_optix_tests csk_optix_${ir})
            target_compile_definitions(csk_optix_tests PRIVATE
                "CSK_IR_${ir}=\"$<TARGET_OBJECTS:csk_optix_${ir}>\"")
            if(source STREQUAL "fixed_sum") # and as PTX (CSK_PTX_<name>)
                csk_optix_ptx(csk_optix_ptx_${ir} optix_${source}.cu ${math})
                add_dependencies(csk_optix_tests csk_optix_ptx_${ir})
                target_compile_definitions(csk_optix_tests PRIVATE
                    "CSK_PTX_${ir}=\"$<TARGET_OBJECTS:csk_optix_ptx_${ir}>\"")
            endif()
        endforeach()
        target_link_libraries(csk_optix_tests PRIVATE CausticsKit::gpu ${CMAKE_DL_LIBS}
                                                      GTest::gtest_main csk_options)
        foreach(cfg "" "O0;CSK_OPTIX_LEVEL_0=1" "validation;CSK_OPTIX_VALIDATION=1")
            set(suffix "")
            set(env ${_csk_env})
            if(cfg)
                list(GET cfg 0 suffix)
                list(GET cfg 1 var)
                string(PREPEND suffix .)
                list(APPEND env ENVIRONMENT ${var})
            endif()
            gtest_discover_tests(csk_optix_tests DISCOVERY_MODE PRE_TEST TEST_SUFFIX "${suffix}"
                                 PROPERTIES LABELS gpu ${env})
        endforeach()
    else()
        message(STATUS "CausticsKit: no OptiX pipeline tests, which need OptiX-IR (nvcc, CMake 3.27)")
    endif()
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
        "-DCSK_C_COMPILER_ARG1=${CMAKE_C_COMPILER_ARG1}"
        "-DCSK_CXX_COMPILER=${CMAKE_CXX_COMPILER}"
        "-DCSK_CXX_COMPILER_ARG1=${CMAKE_CXX_COMPILER_ARG1}"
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

add_subdirectory(cskref)
