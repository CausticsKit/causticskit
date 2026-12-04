# The GPU runtime on a CUDA device (label gpu); each test skips where the process sees none. The
# tests are an OptiX host: they define its function table and load it (optix_stubs.h, dlopen).
set(_oc_env)
if(OPENCAUSTICS_ENABLE_SANITIZERS)
    # CUDA initializes under ASan only with the shadow gap unprotected (critic G13, checked here):
    # without it every test would skip.
    set(_oc_env ENVIRONMENT_MODIFICATION "ASAN_OPTIONS=string_append::protect_shadow_gap=0")
endif()
set(_oc_tests oc_gpu_tests)
add_executable(oc_gpu_tests test_gpu_device.cpp)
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
