# The GPU runtime on a CUDA device (label gpu); each test skips where the process sees none. The
# tests are an OptiX host: they define its function table and load it (optix_stubs.h, dlopen).
set(_csk_env)
if(CAUSTICSKIT_ENABLE_SANITIZERS)
    # CUDA initializes under ASan only with the shadow gap unprotected (critic G13, checked here):
    # without it every test would skip.
    set(_csk_env ENVIRONMENT_MODIFICATION "ASAN_OPTIONS=string_append::protect_shadow_gap=0")
endif()
set(_csk_tests csk_gpu_tests csk_gpu_fault_tests)
add_executable(csk_gpu_tests test_gpu_beams.cpp test_gpu_cull.cpp test_gpu_device.cpp
                             test_gpu_deposits.cpp test_gpu_guide.cpp test_gpu_maps.cpp credit.cu
                             cull.cu deposit.cu)
# A sticky fault ends CUDA in its process (test_gpu_fault.cpp).
add_executable(csk_gpu_fault_tests test_gpu_fault.cpp fault.cu)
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
    gtest_discover_tests(${t} DISCOVERY_MODE PRE_TEST PROPERTIES LABELS gpu ${_csk_env})
endforeach()

# OptiX pipelines over modules of OptiX-IR (optix_harness.h), where tests/cuda can compile them
# (csk_optix_ir). The link test's two modules, the guide's, the pick test's and the kd walk's under
# mr-sanders' fast math and under IEEE arithmetic as the CPU's (-fmad=false), the canary and the
# parity kernel under mr-sanders' flags, the beam and KList tests' under IEEE arithmetic. Each
# test runs at OptiX's default optimization level, at level 0 (.O0) and in validation mode
# (.validation); GuideEmissionMatchesTheCpuAndMrs, IeeePicksAgreeAcrossLevelsAndFollowTheGather
# and KdWalkOnTheDeviceMatchesTheCpuAndTheGas build both levels themselves, and skip .O0.
if(COMMAND csk_optix_ir)
    add_executable(csk_optix_tests optix_harness.cpp test_optix.cpp test_optix_guide.cpp
                                   test_optix_mrs.cpp kd_walk_kernel.cu deposit.cu)
    set_target_properties(csk_optix_tests PROPERTIES
        CUDA_ARCHITECTURES "${CAUSTICSKIT_CUDA_ARCHITECTURES}")
    # The kd walk's plain kernel, under the CPU's arithmetic.
    set_source_files_properties(kd_walk_kernel.cu PROPERTIES COMPILE_OPTIONS -fmad=false)
    # mr-sanders' code (programs.h's core_ref.h) is C++20, as for csk_tests.
    target_compile_features(csk_optix_tests PRIVATE cxx_std_20)
    foreach(ir link_raygen_fast link_hit_fast link_raygen_ieee link_hit_ieee canary_fast
               beam_ieee klist_ieee guide_fast guide_ieee parity_fast pick_fast pick_ieee
               kd_walk_fast kd_walk_ieee)
        string(REGEX REPLACE "_(fast|ieee)$" "" source ${ir})
        set(math)
        if(ir MATCHES "_ieee$")
            set(math -fmad=false)
        endif()
        csk_optix_ir(csk_optix_${ir} ${source}.cu ${math})
        add_dependencies(csk_optix_tests csk_optix_${ir})
        target_compile_definitions(csk_optix_tests PRIVATE
            "CSK_IR_${ir}=\"$<TARGET_OBJECTS:csk_optix_${ir}>\"")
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
