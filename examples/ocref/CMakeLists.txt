# ocref, the reference host: a C++17 consumer of the public API only.
add_executable(ocref main.cpp tier12.cpp s1.cpp hybrid.cpp motion.cpp guided.cpp sppm.cpp
               flavours.cpp fog.cpp)
find_package(Threads REQUIRED)
target_link_libraries(ocref PRIVATE OpenCaustics::runtime Threads::Threads oc_options)
set_target_properties(ocref PROPERTIES CXX_STANDARD 17 CXX_EXTENSIONS OFF) # the public headers' standard
# s1.h's slab test divides by a direction's zero components, as pbrt-v4's Bounds3::IntersectP
# does (IEEE 754 infinities; its compares drop 0 / 0's NaN). MSVC flags that where fog.cpp
# passes its constant kUp. It also hides any such warning from photon.h's walk_ray along kUp.
set_source_files_properties(fog.cpp PROPERTIES COMPILE_OPTIONS $<$<CXX_COMPILER_ID:MSVC>:/wd4723>)

if(OPENCAUSTICS_BUILD_TESTS)
    add_test(NAME ocref_tier1 COMMAND ocref tier1 tier1.pfm
             WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
    add_test(NAME ocref_tier2 COMMAND ocref tier2 tier2.pfm 16
             WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
    set_tests_properties(ocref_tier1 ocref_tier2 PROPERTIES LABELS examples)
    # 16 seeds hold the fitted slope's spread near 0.01 (12 s here); the sanitizers' builds,
    # several times slower, run 4, whose fixed draw passes with less margin, and plan-m4's
    # checks in smoke mode.
    set(_oc_seeds 16)
    set(_oc_smoke "")
    if(OPENCAUSTICS_ENABLE_SANITIZERS OR OPENCAUSTICS_ENABLE_TSAN)
        set(_oc_seeds 4)
        set(_oc_smoke smoke)
    endif()
    add_test(NAME ocref_c1 COMMAND ocref c1 ${_oc_seeds})
    set_tests_properties(ocref_c1 PROPERTIES LABELS consistency)

    add_executable(ocref_tests test_stats.cpp test_s1.cpp)
    # test_s1.cpp's "tests/support.h"
    target_include_directories(ocref_tests PRIVATE "${PROJECT_SOURCE_DIR}")
    target_link_libraries(ocref_tests PRIVATE OpenCaustics::runtime Threads::Threads
                          GTest::gtest_main oc_options)
    set_target_properties(ocref_tests PROPERTIES CXX_STANDARD 17 CXX_EXTENSIONS OFF)
    add_test(NAME ocref_units COMMAND ocref_tests)
    set_tests_properties(ocref_units PROPERTIES LABELS examples)

    add_test(NAME ocref_s1 COMMAND ocref s1 ${_oc_smoke})
    add_test(NAME ocref_c3 COMMAND ocref c3 ${_oc_smoke})
    add_test(NAME ocref_c2 COMMAND ocref c2 ${_oc_smoke})
    add_test(NAME ocref_c5 COMMAND ocref motion ${_oc_smoke})
    add_test(NAME ocref_c5_static COMMAND ocref motion --static)
    set_tests_properties(ocref_s1 ocref_c3 ocref_c2 ocref_c5 ocref_c5_static
                         PROPERTIES LABELS consistency)

    add_test(NAME ocref_tier3 COMMAND ocref tier3 tier3.pfm 8
             WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
    set_tests_properties(ocref_tier3 PROPERTIES LABELS examples)
    add_test(NAME ocref_c1_pairs COMMAND ocref c1 pairs ${_oc_seeds})
    set_tests_properties(ocref_c1_pairs PROPERTIES LABELS consistency)

    add_test(NAME ocref_sppm COMMAND ocref sppm sppm.pfm ${_oc_seeds}
             WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
    set_tests_properties(ocref_sppm PROPERTIES LABELS consistency)

    # PLAN.md 7's failure contract, as each flavour's host meets it (plan-m5 GH8): every third
    # pass refused memory (in S1, c3's and the fog's, the reservation refused is the pass's own
    # guide's, so the pass never starts), passes of 4352 deposits (C1's hold about 4370), or the
    # Pairs guide refused. Each check must still pass, and a run that met no failure fails.
    add_test(NAME ocref_c1_refused COMMAND ocref c1 --refuse-passes 3 ${_oc_seeds})
    add_test(NAME ocref_c1_capacity COMMAND ocref c1 --capacity 4352 ${_oc_seeds})
    add_test(NAME ocref_c1_pairs_refused COMMAND ocref c1 pairs --refuse-guide ${_oc_seeds})
    add_test(NAME ocref_c3_refused COMMAND ocref c3 --refuse-passes 3 ${_oc_smoke})
    add_test(NAME ocref_sppm_refused COMMAND ocref sppm sppm_refused.pfm ${_oc_seeds}
             --refuse-passes 3 WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
    set_tests_properties(ocref_c1_refused ocref_c1_capacity ocref_c1_pairs_refused
                         ocref_c3_refused ocref_sppm_refused PROPERTIES LABELS consistency)

    add_test(NAME ocref_tier1_knn COMMAND ocref tier1 knn tier1_knn.pfm
             WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
    set_tests_properties(ocref_tier1_knn PROPERTIES LABELS examples)
    add_test(NAME ocref_c1_klist COMMAND ocref c1 klist ${_oc_seeds})
    set_tests_properties(ocref_c1_klist PROPERTIES LABELS consistency)

    if(OPENCAUSTICS_ENABLE_BEAMS) # the fog compares against beams
        add_test(NAME ocref_fog COMMAND ocref fog ${_oc_smoke})
        add_test(NAME ocref_fog_collision COMMAND ocref fog --collision ${_oc_smoke})
        add_test(NAME ocref_fog_progressive COMMAND ocref fog --progressive ${_oc_smoke})
        add_test(NAME ocref_fog_refused COMMAND ocref fog --progressive --refuse-passes 3
                                                ${_oc_smoke})
        set_tests_properties(ocref_fog ocref_fog_collision ocref_fog_progressive ocref_fog_refused
                             PROPERTIES LABELS consistency)
    endif()
endif()
