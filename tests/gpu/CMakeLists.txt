# The GPU runtime on a CUDA device (label gpu); each test skips where the process sees none. The
# tests are an OptiX host: they define its function table and load it (optix_stubs.h, dlopen).
set(_oc_env)
if(OPENCAUSTICS_ENABLE_SANITIZERS)
    # CUDA initializes under ASan only with the shadow gap unprotected (critic G13, checked here):
    # without it every test would skip.
    set(_oc_env ENVIRONMENT_MODIFICATION "ASAN_OPTIONS=string_append::protect_shadow_gap=0")
endif()
set(_oc_tests oc_gpu_tests oc_gpu_fault_tests)
add_executable(oc_gpu_tests test_gpu_device.cpp test_gpu_deposits.cpp test_gpu_guide.cpp
                            test_gpu_maps.cpp credit.cu deposit.cu)
# A sticky fault ends CUDA in its process (test_gpu_fault.cpp).
add_executable(oc_gpu_fault_tests test_gpu_fault.cpp fault.cu)
set_target_properties(oc_gpu_tests oc_gpu_fault_tests PROPERTIES
    CUDA_ARCHITECTURES "${OPENCAUSTICS_CUDA_ARCHITECTURES}")
# The device's internals, reachable only when the runtime is linked statically.
get_target_property(_oc_type opencaustics TYPE)
if(_oc_type STREQUAL "STATIC_LIBRARY")
    add_executable(oc_gpu_internal_tests test_gpu_internal.cpp)
    target_compile_features(oc_gpu_internal_tests PRIVATE cxx_std_20)
    target_include_directories(oc_gpu_internal_tests PRIVATE "${PROJECT_SOURCE_DIR}/src")
    if(TARGET TBB::tbb)
        target_link_libraries(oc_gpu_internal_tests PRIVATE TBB::tbb)
    endif()
    list(APPEND _oc_tests oc_gpu_internal_tests)
endif()
foreach(t IN LISTS _oc_tests)
    target_link_libraries(${t} PRIVATE OpenCaustics::gpu CUDA::cuda_driver ${CMAKE_DL_LIBS}
                                       GTest::gtest_main oc_options)
    gtest_discover_tests(${t} DISCOVERY_MODE PRE_TEST PROPERTIES LABELS gpu ${_oc_env})
endforeach()

# OptiX pipelines over modules of OptiX-IR (optix_harness.h), where tests/cuda can compile them
# (oc_optix_ir). The link test's two modules, the guide's, the pick test's and the kd walk's under
# mr-sanders' fast math and under IEEE arithmetic as the CPU's (-fmad=false), the canary and the
# parity kernel under mr-sanders' flags, the beam and KList tests' under IEEE arithmetic. Each
# test runs at OptiX's default optimization level, at level 0 (.O0) and in validation mode
# (.validation); GuideEmissionMatchesTheCpuAndMrs, IeeePicksAgreeAcrossLevelsAndFollowTheGather
# and KdWalkOnTheDeviceMatchesTheCpuAndTheGas build both levels themselves, and skip .O0.
if(COMMAND oc_optix_ir)
    add_executable(oc_optix_tests optix_harness.cpp test_optix.cpp test_optix_guide.cpp
                                  test_optix_mrs.cpp kd_walk_kernel.cu deposit.cu)
    set_target_properties(oc_optix_tests PROPERTIES
        CUDA_ARCHITECTURES "${OPENCAUSTICS_CUDA_ARCHITECTURES}")
    # The kd walk's plain kernel, under the CPU's arithmetic.
    set_source_files_properties(kd_walk_kernel.cu PROPERTIES COMPILE_OPTIONS -fmad=false)
    # mr-sanders' code (programs.h's core_ref.h) is C++20, as for oc_tests.
    target_compile_features(oc_optix_tests PRIVATE cxx_std_20)
    foreach(ir link_raygen_fast link_hit_fast link_raygen_ieee link_hit_ieee canary_fast
               beam_ieee klist_ieee guide_fast guide_ieee parity_fast pick_fast pick_ieee
               kd_walk_fast kd_walk_ieee)
        string(REGEX REPLACE "_(fast|ieee)$" "" source ${ir})
        set(math)
        if(ir MATCHES "_ieee$")
            set(math -fmad=false)
        endif()
        oc_optix_ir(oc_optix_${ir} ${source}.cu ${math})
        add_dependencies(oc_optix_tests oc_optix_${ir})
        target_compile_definitions(oc_optix_tests PRIVATE
            "OC_IR_${ir}=\"$<TARGET_OBJECTS:oc_optix_${ir}>\"")
    endforeach()
    target_link_libraries(oc_optix_tests PRIVATE OpenCaustics::gpu ${CMAKE_DL_LIBS}
                                                 GTest::gtest_main oc_options)
    foreach(cfg "" "O0;OC_OPTIX_LEVEL_0=1" "validation;OC_OPTIX_VALIDATION=1")
        set(suffix "")
        set(env ${_oc_env})
        if(cfg)
            list(GET cfg 0 suffix)
            list(GET cfg 1 var)
            string(PREPEND suffix .)
            list(APPEND env ENVIRONMENT ${var})
        endif()
        gtest_discover_tests(oc_optix_tests DISCOVERY_MODE PRE_TEST TEST_SUFFIX "${suffix}"
                             PROPERTIES LABELS gpu ${env})
    endforeach()
else()
    message(STATUS "OpenCaustics: no OptiX pipeline tests, which need OptiX-IR (nvcc, CMake 3.27)")
endif()
