# Microbenchmarks

google-benchmark over the CPU runtime and core (PLAN.md 9, M1's baseline). It uses an
installed google-benchmark 1.x of at least 1.8, else fetches v1.10.0.

```sh
cmake -S . -B build-bench -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DOPENCAUSTICS_BUILD_BENCHMARKS=ON -DOPENCAUSTICS_BUILD_TESTS=OFF
cmake --build build-bench --target oc_bench
build-bench/bin/oc_bench --benchmark_list_tests
build-bench/bin/oc_bench --benchmark_filter='^lookup/pick/' --benchmark_min_time=0.1s
```

| Name | Measures |
|---|---|
| `build/lib/<policy>/<dist>/n:<N>/threads:<1\|all>` | `PhotonMap::build` of a pass already filled, by policy: `knn` (16), `global`, `deposited`, `timed_knn` |
| `build/mrs/<knn\|timed_knn>/...` | mr-sanders' build (`tests/mrs/photon_map_ref.h`) of the same deposits |
| `lookup/<pick\|gather\|gather_knn>/lib/<dist>/n:<N>/density:<K>` | one lookup; `found` is the mean number of photons in a query's kernel |
| `lookup/pick/mrs/...` | mr-sanders' `photon_query` on the same tree |
| `q17/<pick\|gather>/<split\|interleaved>/...[/threads:<T>]` | Q17's two layouts, on one thread or every CPU the process may use |
| `guide/<build\|update\|sample>/lights:<L>/casters:<C>` | a Pairs guide with 256 cells a pair |
| `beams/build/n:<N>/threads:<1\|all>`, `beams/gather/n:<N>` | a beam pass's BVH build, and one camera ray's gather through `oc::HgMedium` |

The deposits lie on a plane. `caustic` is mr-sanders' map test input: two thirds in a
Gaussian focus and a third uniform over the square. `uniform` covers the square. A lookup
map's radii are `Knn(K)`, so a query finds about K photons. The queries are drawn like
the deposits and taken in random order. Before timing, each lookup map checks that the
library's pick, mr-sanders' `photon_query` and both Q17 layouts return the same bits, and
the same for gathers; otherwise its benchmarks are skipped with an error.

**Q17** (PLAN.md 12) is answered by `q17/*/split/*` against `q17/*/interleaved/*`. The
split layout is the library's: 24 B nodes, with the payload in a second array in the same
order. The interleaved layout is mr-sanders' 56 B `SurfacePhoton`, with the tree's fields
inside the record. Both layouts hold the same tree, run the same queries, and share one
pick and one gather, which read the payload only for photons inside the kernel. Each layout
walks the tree with its own copy of the same walk, so the layout is the only difference.

**Library against mr-sanders:** `build/lib/<knn|timed_knn>/*/threads:1` against
`build/mrs/*`, and `lookup/pick/lib/*` against `lookup/pick/mrs/*`. The reference build
runs serially, so the builds are compared on one thread. Both builds' times include
joining the host's blocks and freeing them, as mr-sanders' `photon_tracer.cpp` does.

## Baseline

Measure with nothing else running on the machine, on AC power, and record the power
profile. On this i7-13700H, `lscpu -e` shows the P-cores as CPUs 0-11 (MAXMHZ 4800-5000,
two threads each) and the E-cores as 12-19 (3700). One-thread runs are pinned to one
5.0 GHz P-core thread and all-thread runs to the P-cores, so no run lands on an E-core.
Every run is its own process. The two halves of each A/B pair run in ABBA order, and the
medians of A1+A2 are compared with those of B1+B2.

```sh
B=build-bench/bin/oc_bench
ONE='taskset -c 4'
ALL='taskset -c 0-11'
run() {  # pinning, filter, output, [min_time, warm-up]
  $1 $B --benchmark_filter="$2" --benchmark_repetitions=10 \
        --benchmark_min_time="${4:-0.5s}" --benchmark_min_warmup_time="${5:-0.2}" \
        --benchmark_display_aggregates_only=true \
        --benchmark_out_format=json --benchmark_out="$3.json"
}
abba() {  # pinning, filter A, filter B, output, [min_time, warm-up]
  run "$1" "$2" "$4-A1" "$5" "$6"; run "$1" "$3" "$4-B1" "$5" "$6"
  run "$1" "$3" "$4-B2" "$5" "$6"; run "$1" "$2" "$4-A2" "$5" "$6"
}
SPLIT12='^q17/[a-z]+/split/.*/threads:'

abba "$ONE" '^build/lib/(knn|timed_knn)/.*/threads:1/' '^build/mrs/' build
abba "$ONE" '^lookup/pick/lib/' '^lookup/pick/mrs/' pick
abba "$ONE" '^q17/[a-z]+/split/' '^q17/[a-z]+/interleaved/' q17
run "$ALL" "$SPLIT12" q17-all-soak 6s 2.4  # discarded
abba "$ALL" "$SPLIT12" '^q17/[a-z]+/interleaved/.*/threads:' q17-all 6s 2.4
run "$ONE" '^build/lib/(global|deposited)/.*/threads:1/' build-1
run "$ALL" '^build/.*/threads:all/' build-all
run "$ONE" '^lookup/gather' gather
run "$ONE" '^guide/' guide
run "$ONE" '^beams/(build/.*/threads:1/|gather/)' beams-1
run "$ALL" '^beams/build/.*/threads:all/' beams-all
```

Under `$ONE` the Q17 benchmarks have no threaded variant. A lookup map is built once and
reused for every benchmark that reads it, which relies on the benchmarks running in
registration order, so do not pass `--benchmark_enable_random_interleaving`.
google-benchmark holds a threaded benchmark's minimum time against its threads' times
summed and aims at 1.4 times it (1.10 `benchmark_runner.cc`), so a repetition lasts at
least min_time / T, about 1.4 min_time / T. `q17-all` therefore scales both times by
T = 12, for at least 0.5 s a repetition. The discarded `q17-all-soak` run heats the
package first. An A1 that starts cooler than the runs after it (44-65 °C at M1, against
100 °C) runs its first minute at a higher clock, a step that ABBA does not cancel.

M1's results are in [BASELINE.md](BASELINE.md).
