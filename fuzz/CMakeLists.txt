# libFuzzer targets over the runtime that OPENCAUSTICS_BUILD_FUZZERS instruments
# (cmake/OpenCausticsOptions.cmake). ctest (label fuzz) runs each over its corpus and
# regress/ inputs in libFuzzer's regression mode, which a list of files selects; README.md
# says how to fuzz.
set(_targets photon_map guide)
if(OPENCAUSTICS_ENABLE_BEAMS)
    list(APPEND _targets beam_map)
endif()
foreach(t ${_targets})
    add_executable(fuzz_${t} fuzz_${t}.cpp)
    target_compile_features(fuzz_${t} PRIVATE cxx_std_20)
    target_include_directories(fuzz_${t} PRIVATE "${PROJECT_SOURCE_DIR}/tests")
    target_link_libraries(fuzz_${t} PRIVATE OpenCaustics::runtime GTest::gtest oc_options)
    target_link_options(fuzz_${t} PRIVATE -fsanitize=fuzzer)
    file(GLOB _seeds CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/corpus/fuzz_${t}/*"
         "${CMAKE_CURRENT_SOURCE_DIR}/regress/fuzz_${t}/*")
    add_test(NAME fuzz_${t} COMMAND fuzz_${t} ${_seeds})
    set_tests_properties(fuzz_${t} PROPERTIES LABELS fuzz)
endforeach()
if(TARGET fuzz_beam_map)
    target_link_libraries(fuzz_beam_map PRIVATE embree) # a host RTCDevice
endif()
