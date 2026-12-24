# C++17 consumers of the public API only.
find_package(Threads REQUIRED)
foreach(t path_tracer caustic_map progressive guided motion fog)
    add_executable(example_${t} ${t}.cpp)
    target_link_libraries(example_${t} PRIVATE CausticsKit::runtime Threads::Threads csk_options)
    set_target_properties(example_${t} PROPERTIES CXX_STANDARD 17 CXX_EXTENSIONS OFF)
    list(APPEND _csk_examples ${t})
endforeach()
if(CAUSTICSKIT_ENABLE_GPU)
    add_executable(example_gpu gpu.cu)
    target_link_libraries(example_gpu PRIVATE CausticsKit::gpu csk_options)
    set_target_properties(example_gpu PROPERTIES CUDA_ARCHITECTURES
                          "${CAUSTICSKIT_CUDA_ARCHITECTURES}" CUDA_STANDARD 17 CXX_STANDARD 17)
    list(APPEND _csk_examples gpu)
endif()
if(CAUSTICSKIT_BUILD_TESTS)
    foreach(t IN LISTS _csk_examples)
        add_test(NAME example_${t} COMMAND example_${t}
                 WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
        set_tests_properties(example_${t} PROPERTIES LABELS examples)
    endforeach()
    if(CAUSTICSKIT_ENABLE_GPU)
        # Skipped without a CUDA device or driver, as the GPU tests are.
        set_tests_properties(example_gpu PROPERTIES LABELS "examples;gpu"
                             SKIP_REGULAR_EXPRESSION "cudaGetDeviceCount: ")
    endif()
endif()
