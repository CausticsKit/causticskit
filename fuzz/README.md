# Fuzzing

libFuzzer targets over the runtime's inputs (PLAN.md 9). Each aborts where an outcome breaks
`causticskit.h`, and each refuses the memory reservation the input picks, which the call
that meets it must report as `CSK_ERROR_OUT_OF_MEMORY`.

- `fuzz_photon_map`: appends, `cskPhotonMapBuild` under a budget of 1 to 64 MiB, then
  `cskPhotonMapGather` against brute force and `csk::gather_ray`; the same map on four threads
  must match bitwise.
- `fuzz_guide`: Pairs and Power builds, credits, `cskGuideAddFeedback`, `cskGuideUpdate`, a
  store and load round trip, and `cskGuideLoad` on the input's bytes.
- `fuzz_beam_map` (with `CAUSTICSKIT_ENABLE_BEAMS`): a beam pass, `cskBeamMapBuild` on a host
  Embree device whose memory monitor refuses as the library's does, then `cskBeamMapGather`.

Build with clang, ASan and UBSan; ctest runs each target over `corpus/` and `regress/`
(label `fuzz`):

```sh
cmake -S . -B build-fuzz -G Ninja -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
    -DCAUSTICSKIT_ENABLE_SANITIZERS=ON -DCAUSTICSKIT_BUILD_FUZZERS=ON
cmake --build build-fuzz && ctest --test-dir build-fuzz -L fuzz
```

A milestone fuzzes each target for 600 s, then folds what it found into the corpus, keeping
the files `cover.py` picks for their edges, 20 KiB a target, so that the inputs stay under
64 KiB (a plain `-merge=1` keeps more than that). It runs in the build directory, which git
ignores:

```sh
cd build-fuzz && rm -rf new merged kept guide.ctl && mkdir new merged kept
bin/fuzz_guide new ../fuzz/corpus/fuzz_guide -max_total_time=600 -rss_limit_mb=2048 \
    -timeout=10 -jobs=4 -workers=4
bin/fuzz_guide -merge=1 -merge_control_file=guide.ctl merged ../fuzz/corpus/fuzz_guide new
../fuzz/cover.py guide.ctl 20480 | xargs cp -t kept
rm ../fuzz/corpus/fuzz_guide/* && mv kept/* ../fuzz/corpus/fuzz_guide/
cat ../fuzz/corpus/*/* ../fuzz/regress/*/* | wc -c
```

A crash's input is minimised (`-minimize_crash=1 -runs=10000`). Once fixed, or excepted in
the target as a known breach, it goes in `regress/<target>/`, as does an input that catches
a mutant the corpus misses: the fold leaves that directory alone, and ctest replays it.
