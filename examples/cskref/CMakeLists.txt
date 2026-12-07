# cskref, the reference host: a C++17 consumer of the public API only.
add_executable(cskref cskref.cpp)
target_link_libraries(cskref PRIVATE CausticsKit::runtime csk_options)
set_target_properties(cskref PROPERTIES CXX_STANDARD 17 CXX_EXTENSIONS OFF) # the public headers' standard

if(CAUSTICSKIT_BUILD_TESTS)
    add_test(NAME cskref_tier1 COMMAND cskref tier1 tier1.pfm
             WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
    add_test(NAME cskref_tier2 COMMAND cskref tier2 tier2.pfm 16
             WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
    set_tests_properties(cskref_tier1 cskref_tier2 PROPERTIES LABELS examples)
    # 16 seeds hold the fitted slope's spread near 0.01 (12 s here); the sanitizers' builds,
    # several times slower, run 4, whose fixed draw passes with less margin.
    set(_csk_seeds 16)
    if(CAUSTICSKIT_ENABLE_SANITIZERS OR CAUSTICSKIT_ENABLE_TSAN)
        set(_csk_seeds 4)
    endif()
    add_test(NAME cskref_c1 COMMAND cskref c1 ${_csk_seeds})
    set_tests_properties(cskref_c1 PROPERTIES LABELS consistency)
endif()
