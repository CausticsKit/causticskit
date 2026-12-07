# cskref, the reference host: a C++17 consumer of the public API only.
add_executable(cskref main.cpp tier12.cpp s1.cpp hybrid.cpp motion.cpp guided.cpp sppm.cpp
               flavours.cpp fog.cpp)
find_package(Threads REQUIRED)
target_link_libraries(cskref PRIVATE CausticsKit::runtime Threads::Threads csk_options)
set_target_properties(cskref PROPERTIES CXX_STANDARD 17 CXX_EXTENSIONS OFF) # the public headers' standard
# s1.h's slab test divides by a direction's zero components, as pbrt-v4's Bounds3::IntersectP
# does (IEEE 754 infinities; its compares drop 0 / 0's NaN). MSVC flags that where fog.cpp
# passes its constant kUp. It also hides any such warning from photon.h's walk_ray along kUp.
set_source_files_properties(fog.cpp PROPERTIES COMPILE_OPTIONS $<$<CXX_COMPILER_ID:MSVC>:/wd4723>)

if(CAUSTICSKIT_BUILD_TESTS)
    add_test(NAME cskref_tier1 COMMAND cskref tier1 tier1.pfm
             WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
    add_test(NAME cskref_tier2 COMMAND cskref tier2 tier2.pfm 16
             WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
    set_tests_properties(cskref_tier1 cskref_tier2 PROPERTIES LABELS examples)
    # 16 seeds hold the fitted slope's spread near 0.01 (12 s here); the sanitizers' builds,
    # several times slower, run 4, whose fixed draw passes with less margin, and plan-m4's
    # checks in smoke mode.
    set(_csk_seeds 16)
    set(_csk_smoke "")
    if(CAUSTICSKIT_ENABLE_SANITIZERS OR CAUSTICSKIT_ENABLE_TSAN)
        set(_csk_seeds 4)
        set(_csk_smoke smoke)
    endif()
    add_test(NAME cskref_c1 COMMAND cskref c1 ${_csk_seeds})
    set_tests_properties(cskref_c1 PROPERTIES LABELS consistency)

    add_executable(cskref_tests test_stats.cpp test_s1.cpp)
    # test_s1.cpp's "tests/support.h"
    target_include_directories(cskref_tests PRIVATE "${PROJECT_SOURCE_DIR}")
    target_link_libraries(cskref_tests PRIVATE CausticsKit::runtime Threads::Threads
                          GTest::gtest_main csk_options)
    set_target_properties(cskref_tests PROPERTIES CXX_STANDARD 17 CXX_EXTENSIONS OFF)
    add_test(NAME cskref_units COMMAND cskref_tests)
    set_tests_properties(cskref_units PROPERTIES LABELS examples)

    add_test(NAME cskref_s1 COMMAND cskref s1 ${_csk_smoke})
    add_test(NAME cskref_c3 COMMAND cskref c3 ${_csk_smoke})
    add_test(NAME cskref_c2 COMMAND cskref c2 ${_csk_smoke})
    add_test(NAME cskref_c5 COMMAND cskref motion ${_csk_smoke})
    add_test(NAME cskref_c5_static COMMAND cskref motion --static)
    set_tests_properties(cskref_s1 cskref_c3 cskref_c2 cskref_c5 cskref_c5_static
                         PROPERTIES LABELS consistency)

    add_test(NAME cskref_tier3 COMMAND cskref tier3 tier3.pfm 8
             WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
    set_tests_properties(cskref_tier3 PROPERTIES LABELS examples)
    add_test(NAME cskref_c1_pairs COMMAND cskref c1 pairs ${_csk_seeds})
    set_tests_properties(cskref_c1_pairs PROPERTIES LABELS consistency)

    add_test(NAME cskref_sppm COMMAND cskref sppm sppm.pfm ${_csk_seeds}
             WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
    set_tests_properties(cskref_sppm PROPERTIES LABELS consistency)

    # PLAN.md 7's failure contract, as each flavour's host meets it (plan-m5 GH8): every third
    # pass refused memory (in S1, c3's and the fog's, the reservation refused is the pass's own
    # guide's, so the pass never starts), passes of 4352 deposits (C1's hold about 4370), or the
    # Pairs guide refused. Each check must still pass, and a run that met no failure fails.
    add_test(NAME cskref_c1_refused COMMAND cskref c1 --refuse-passes 3 ${_csk_seeds})
    add_test(NAME cskref_c1_capacity COMMAND cskref c1 --capacity 4352 ${_csk_seeds})
    add_test(NAME cskref_c1_pairs_refused COMMAND cskref c1 pairs --refuse-guide ${_csk_seeds})
    add_test(NAME cskref_c3_refused COMMAND cskref c3 --refuse-passes 3 ${_csk_smoke})
    add_test(NAME cskref_sppm_refused COMMAND cskref sppm sppm_refused.pfm ${_csk_seeds}
             --refuse-passes 3 WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
    set_tests_properties(cskref_c1_refused cskref_c1_capacity cskref_c1_pairs_refused
                         cskref_c3_refused cskref_sppm_refused PROPERTIES LABELS consistency)

    add_test(NAME cskref_tier1_knn COMMAND cskref tier1 knn tier1_knn.pfm
             WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
    set_tests_properties(cskref_tier1_knn PROPERTIES LABELS examples)
    add_test(NAME cskref_c1_klist COMMAND cskref c1 klist ${_csk_seeds})
    set_tests_properties(cskref_c1_klist PROPERTIES LABELS consistency)

    if(CAUSTICSKIT_ENABLE_BEAMS) # the fog compares against beams
        add_test(NAME cskref_fog COMMAND cskref fog ${_csk_smoke})
        add_test(NAME cskref_fog_collision COMMAND cskref fog --collision ${_csk_smoke})
        add_test(NAME cskref_fog_progressive COMMAND cskref fog --progressive ${_csk_smoke})
        add_test(NAME cskref_fog_refused COMMAND cskref fog --progressive --refuse-passes 3
                                                 ${_csk_smoke})
        set_tests_properties(cskref_fog cskref_fog_collision cskref_fog_progressive cskref_fog_refused
                             PROPERTIES LABELS consistency)
    endif()
endif()
