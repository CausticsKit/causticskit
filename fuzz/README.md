# Fuzzing

libFuzzer targets over the runtime's inputs (PLAN.md 9). Each aborts where an outcome breaks
`opencaustics.h`, and each refuses the memory reservation the input picks, which the call
that meets it must report as `OC_ERROR_OUT_OF_MEMORY`.

- `fuzz_photon_map`: appends, `ocPhotonMapBuild` under a budget of 1 to 64 MiB, then
  `ocPhotonMapGather` against brute force and `oc::gather_ray`; the same map on four threads
  must match bitwise.
- `fuzz_guide`: Pairs and Power builds, credits, `ocGuideAddFeedback`, `ocGuideUpdate`, a
  store and load round trip, and `ocGuideLoad` on the input's bytes.
- `fuzz_beam_map` (with `OPENCAUSTICS_ENABLE_BEAMS`): a beam pass, `ocBeamMapBuild` on a host
  Embree device whose memory monitor refuses as the library's does, then `ocBeamMapGather`.

Build with clang, ASan and UBSan; ctest runs each target over `corpus/` (label `fuzz`):

```sh
cmake -S . -B build-fuzz -G Ninja -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
    -DOPENCAUSTICS_ENABLE_SANITIZERS=ON -DOPENCAUSTICS_BUILD_FUZZERS=ON
cmake --build build-fuzz && ctest --test-dir build-fuzz -L fuzz
```

A milestone fuzzes each target for 600 s, then folds what it found into the corpus, keeping
the files `cover.py` picks for their edges, 20 KiB a target, so that the corpus stays under
64 KiB (a plain `-merge=1` keeps more than that):

```sh
mkdir -p new merged kept
build-fuzz/bin/fuzz_guide new fuzz/corpus/fuzz_guide -max_total_time=600 -rss_limit_mb=2048 \
    -timeout=10 -jobs=4 -workers=4
build-fuzz/bin/fuzz_guide -merge=1 -merge_control_file=guide.ctl merged fuzz/corpus/fuzz_guide new
fuzz/cover.py guide.ctl 20480 | xargs cp -t kept
rm fuzz/corpus/fuzz_guide/* && mv kept/* fuzz/corpus/fuzz_guide/
cat fuzz/corpus/*/* | wc -c
```

A crash's input is minimised (`-minimize_crash=1 -runs=10000`), and once fixed it joins the
corpus, where ctest keeps it.
