# ocref, the reference host: a C++17 consumer of the public API only.
add_executable(ocref ocref.cpp)
target_link_libraries(ocref PRIVATE OpenCaustics::runtime oc_options)
set_target_properties(ocref PROPERTIES CXX_STANDARD 17 CXX_EXTENSIONS OFF) # the public headers' standard

if(OPENCAUSTICS_BUILD_TESTS)
    add_test(NAME ocref_tier1 COMMAND ocref tier1 tier1.pfm
             WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
    add_test(NAME ocref_tier2 COMMAND ocref tier2 tier2.pfm 16
             WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
    set_tests_properties(ocref_tier1 ocref_tier2 PROPERTIES LABELS examples)
    # 16 seeds hold the fitted slope's spread near 0.01 (12 s here); the sanitizers' builds,
    # several times slower, run 4, whose fixed draw passes with less margin.
    set(_oc_seeds 16)
    if(OPENCAUSTICS_ENABLE_SANITIZERS OR OPENCAUSTICS_ENABLE_TSAN)
        set(_oc_seeds 4)
    endif()
    add_test(NAME ocref_c1 COMMAND ocref c1 ${_oc_seeds})
    set_tests_properties(ocref_c1 PROPERTIES LABELS consistency)
endif()
