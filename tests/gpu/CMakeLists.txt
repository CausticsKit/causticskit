# The GPU runtime on a CUDA device (label gpu); each test skips where the process sees none.
add_executable(oc_gpu_tests test_gpu_device.cpp)
target_link_libraries(oc_gpu_tests PRIVATE OpenCaustics::gpu GTest::gtest_main oc_options)
set(_oc_env)
if(OPENCAUSTICS_ENABLE_SANITIZERS)
    # CUDA initializes under ASan only with the shadow gap unprotected (critic G13, checked here):
    # without it every test would skip.
    set(_oc_env ENVIRONMENT_MODIFICATION "ASAN_OPTIONS=string_append::protect_shadow_gap=0")
endif()
gtest_discover_tests(oc_gpu_tests DISCOVERY_MODE PRE_TEST PROPERTIES LABELS gpu ${_oc_env})
