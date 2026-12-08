# Microbenchmarks

google-benchmark over the CPU runtime and core (PLAN.md 9, M1's baseline). It uses an
installed google-benchmark 1.x of at least 1.8, else fetches v1.10.0.

```sh
cmake -S . -B build-bench -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCAUSTICSKIT_BUILD_BENCHMARKS=ON -DCAUSTICSKIT_BUILD_TESTS=OFF
cmake --build build-bench --target csk_bench
build-bench/bin/csk_bench --benchmark_list_tests
build-bench/bin/csk_bench --benchmark_filter='^lookup/pick/' --benchmark_min_time=0.1s
```

| Name | Measures |
|---|---|
| `build/lib/<policy>/<dist>/n:<N>/threads:<1\|all>` | `PhotonMap::build` of a pass already filled, by policy: `knn` (16), `global`, `deposited`, `timed_knn` |
| `build/sppm/<deposited\|per_query>/n:<N>/threads:<1\|all>[/pbrt_pool]` | SPPM's visible points (Deposited, an 8 B record) or deposits (PerQuery, 28 B), N = 16384, 32768 or 262144, on the default backend or the pbrt-like pool |
| `build/sppm/<deposited\|per_query>/n:<M>/threads:1` | the same builds of M = 512, 1024, ..., 8192, with new data every build, for the tree's task grain (`kTreeTask`) |
| `push/lib/knn/caustic/n:<N>/threads:all`, `push/sppm/<deposited\|per_query>/n:<N>/threads:all` | the same builds' deposits pushed by the host's tasks, a block each on every CPU through the pbrt-like pool, then built: the pass's appends, its take and the build, timed together (`push_ms` is the push's part). Blocks of 4096 deposits, or for SPPM a pbrt-v4 `ParallelFor` range, max(1, N / 8T) |
| `build/mrs/<knn\|timed_knn>/...` | mr-sanders' build (`tests/mrs/photon_map_ref.h`) of the same deposits |
| `lookup/<pick\|gather\|gather_knn>/lib/<dist>/n:<N>/density:<K>` | one lookup; `found` is the mean number of photons in a query's kernel |
| `lookup/pick/mrs/...` | mr-sanders' `photon_query` on the same tree |
| `q17/<pick\|gather>/<split\|interleaved>/...[/threads:<T>]` | Q17's two layouts, on one thread or every CPU the process may use |
| `lookup/point/deposited/vps:<V>/photons:<P>` | SPPM's classic style: one deposit's point query over the V visible points |
| `lookup/ball/per_query/vps:<V>/photons:<P>` | SPPM's photon-storing style: one visible point's ball query over the P deposits |
| `sppm/<dump>/<point/deposited\|ball/per_query\|build/...>` | the same lookups and builds on an iteration pbrt-v4 dumped, with `CSK_BENCH_SPPM_DIR` |
| `guide/<build\|update\|sample>/lights:<L>/casters:<C>` | a Pairs guide with 256 cells a pair |
| `guide/credit/<lib\|cas>/lights:16/casters:256/real_time/threads:<CPUs>` | one credit, from every CPU at once, into that guide's 2^20 cells, drawn as `guide/update`'s: the library's add (`lib`), or a compare-and-swap loop (`cas`, plan-m5 GH10's candidate), each stopping at UINT64_MAX and checked first |
| `beams/<build\|build_timed\|build_low>/n:<N>/threads:<1\|all>`, `beams/gather/n:<N>` | a beam pass's build (its BVH; a timed pass's widths in time too; the BVH at Embree's `LOW`), and one camera ray's gather through `csk::HgMedium` |
| `gather_ray/<lib\|boxes>/<fog\|shaft>/<straight\|cone\|unclipped>` | a camera's rays' `gather_ray`s, through `csk::HgMedium`'s volume functor (`ray`: the time a ray): the library's (`lib`, arm A), or over Jar08's per-node boxes (`boxes`, arm B) |
| `gather_ray/build/boxes/<fog\|shaft>` | arm B's boxes, built on one thread (`bytes`: 24 B a range) |

The deposits lie on a plane. `caustic` is mr-sanders' map test input: two thirds in a
Gaussian focus and a third uniform over the square. `uniform` covers the square. A lookup
map's radii are `Knn(K)`, so a query finds about K photons. The queries are drawn like
the deposits and taken in random order. Before timing, each lookup map checks that the
library's pick, mr-sanders' `photon_query` and both Q17 layouts return the same bits, and
that both layouts' gathers do (`csk::gather` visits them in its own scan's order, so its
sum is not compared); otherwise its benchmarks are skipped with an error.

**Q17** (PLAN.md 12) is answered by `q17/*/split/*` against `q17/*/interleaved/*`. The
split layout is the library's: 24 B nodes, with the payload in a second array in the same
order. The interleaved layout is mr-sanders' 56 B `SurfacePhoton`, with the tree's fields
inside the record. Both layouts hold the same tree, run the same queries, and share one
pick and one gather, which read the payload only for photons inside the kernel. Each layout
walks the tree with its own copy of the walk, which up to 0.1 was the same walk, so the
layout was the only difference. Since 0.2 the library's walk pushes fewer ranges (the walk
cuts, `include/causticskit/photon.h`), so `split` measures the library's layout and its
walk at `kLeaf`; `lookup/gather/lib` measures `csk::gather`, which scans ranges of
`kGatherScan`.

A build's counters are its phases in ms, `<phase>_ms` for take, copy, top, bottom,
payload, radius and reach (the `photon_map.<phase>_seconds` stats, `causticskit.h`), and
the parallel loops it dispatched (`device.dispatches`).

**SPPM** (the pbrt-v4 fork's two library styles) has two sides per iteration: visible
points, each with its pixel's radius, and photon deposits. The classic style builds the
visible points with the Deposited policy and point-queries them from each deposit
(`q.r = 0`); the visitor reads the pixel, pbrt's `SPPMPixel*`. The photon-storing style
builds the deposits with the PerQuery policy and ball-queries them from each visible point
at its radius; the visitor reads pbrt's 28 B `SPPMPhoton`. Both use the Uniform kernel.
Queries run in their host's order: deposits in trace order, visible points in scanline
order. Each benchmark iteration is one query, and all of a style's queries run before any
repeats. Counters, per query: `found` (pairs), `pops` (ranges the walk pops, i.e. calls
to reach2) and `visits` (nodes it distance-tests). `pairs` is the total over all queries.
It must be the same in both styles, or both styles' benchmarks are skipped with an error
(`PhotonMap.StylesFindTheSamePairs` is the exact test).

The synthetic iterations model 128^2 and 512^2 pixels, each with as many photons as pixels
(pbrt's default): 40960 and 262144 deposits. Their shapes are unsourced. One visible point
per pixel is jittered over the receiver (z = 0, the unit square). Their radius r0 is 1.5
pixels at 128^2, near caustic-glass's 0.08 over its floor's pixels. A quarter of them, a
band no photon reached, keep r0; the rest have shrunk to 0.33 r0. Half of the deposits lie
on the receiver, as `caustic`'s do. The other half lie on a sphere above it, a caster where
no visible point lies, so those queries find nothing; since 0.2 they end at the root box
(`PhotonMapView::lo`, `hi`).

**The task grain.** A build splits levels until its subtrees hold fewer than `kTreeTask`
deposits, then runs one task a subtree (`src/photon_map.cpp`). In the one-thread builds
of 512 to 8192 deposits, a build below the grain is one serial task, and one above it
runs its 2^L tasks one after another, L being the levels it splits, so `bottom_ms` / 2^L
is a task's time. oneTBB asks tasks to take at least 100,000 cycles [oneTBB Developer
Guide, Controlling Chunking]; run these pinned to one P-core thread and note its clock.
Each build takes new synthetic data (the next seed, untimed): on the same deposits
every build the branch predictor learns builds of up to about 2^10 deposits, and SPPM
builds new ones every iteration.

`CSK_BENCH_SPPM_DIR=<dir>` adds the `sppm/*` family. Every `<name>.vp` in `<dir>` needs a
`<name>.ph` beside it. The `.vp` file holds one iteration's visible points as raw
native-endian float32 (x, y, z, r); the `.ph` file holds that iteration's deposits as
(x, y, z). A visible point whose r is not finite and > 0 is dropped.

The pbrt-v4 fork's profiling build writes them (`SPPM_DUMP`, `csk/prof/regions.patch`).
`<film>-it<k>.ph` holds every photon hit past the first bounce: the classic style's
queries, so its `point/deposited` and `build/deposited` cases model `visiblepoints`. Its
`ball/per_query` and `build/per_query` cases model `photons` without the cull
(`SPPM_PROF_NOCULL`). Under the `photons` lookup the dump also writes
`<film>-it<k>-kept.ph`, the hits the cull stores, beside a copy of the `.vp`; that
`<name>-kept` dataset's `ball/per_query` and `build/per_query` model the map `photons`
builds.

The **pbrt-like pool** (`pbrt_pool`) schedules as pbrt-v4's `ParallelFor`
(`src/pbrt/util/parallel.cpp:66-102` and `291-305` at 20e41fd). It has T - 1 workers, and
the calling thread helps. Each thread takes chunks of max(1, n / 8T) indices under one
mutex. One condition variable, notified (all) when a loop is enqueued and when one
finishes, wakes them. T is the number of CPUs the process may use. pbrt-v4 is Apache-2.0
only, so the pool is written from that behaviour and contains none of pbrt's code. It
only approximates pbrt's dispatch: timers inside pbrt remain the authority.

**Volume points** (plan-m4 4.5) compare two walks for `gather_ray`. Arm A is the
library's: implicit kd boxes grown by each range's reach, clipped to the query's radius
r(t). Arm B is Jar08 Alg. 1: a 24 B box a range, over its balls, which no query radius
narrows. At 8 photons a leaf that is about 6 B a node (Jar08 boxes every node: 24 B); the
bench keeps the boxes sparse, at each range's middle. Both run the same photon test, and
before timing every ray's (i, t, w) must be bitwise the same in both arms, or the map's
benchmarks are skipped with an error. `shaft` is 2^20 photons in the unit cube under
Knn(32): uniform, and a Gaussian shaft along x (sigma 0.05) whose axis is 10 times as
dense; its shape is unsourced. `fog` is the map `cskref fog --dump <file>` writes (one
seed's volume points, Knn(32)), with `CSK_BENCH_FOG=<file>`. `straight` rays are an
orthographic camera's 128^2, of half a pixel's radius (the fog's own, from the dump);
`cone` rays a pinhole's, as far below the map as it is wide, widening by half a pixel's
angle; `unclipped` the straight rays at the photons' own radii (r0 = 0), as Jar08's
estimate and `cskref fog --progressive` query. Counters, per ray: `found` (photons),
`pops` (box tests; arm A's calls to its reach) and `visits` (nodes distance-tested).

**Library against mr-sanders:** `build/lib/<knn|timed_knn>/*/threads:1` against
`build/mrs/*`, and `lookup/pick/lib/*` against `lookup/pick/mrs/*`. The reference build
runs serially, so the builds are compared on one thread. Both builds' times include
taking the host's blocks and freeing them: the reference joins them, as mr-sanders'
`photon_tracer.cpp` does, and the library reads them in place.

## Baseline

Measure with nothing else running on the machine, on AC power, and record the power
profile. On this i7-13700H, `lscpu -e` shows the P-cores as CPUs 0-11 (MAXMHZ 4800-5000,
two threads each) and the E-cores as 12-19 (3700). One-thread runs are pinned to one
5.0 GHz P-core thread and all-thread runs to the P-cores, so no run lands on an E-core.
`credit` runs a thread a CPU (ThreadPerCpu counts all 20), so it is unpinned and lands on
the E-cores too. Every run is its own process. The two halves of each A/B pair run in ABBA
order, and the medians of A1+A2 are compared with those of B1+B2.

Two builds differ in code layout as well as in code, which can move a ratio by a few
percent with no change in work [Mytkowicz et al. 2009, "Producing Wrong Data Without Doing
Anything Obviously Wrong!", ASPLOS; Curtsinger & Berger 2013, "STABILIZER: Statistically
Sound Performance Evaluation", ASPLOS]. An interval over the rounds of two fixed binaries
holds run-to-run noise only. To tell a small effect from layout, run A/A arms in the same
rounds: A relinked with lld's `--shuffle-sections=.text*=<seed>`, which permutes the input
sections. Judge each case against its own arms: B/A is a change only if its interval lies
beyond that case's largest |log A'/A| estimate.

```sh
B=build-bench/bin/csk_bench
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
run "$ONE" '^guide/(build|update|sample)/' guide
run "" '^guide/credit/lib/' credit-soak 10s 4  # discarded
abba "" '^guide/credit/lib/' '^guide/credit/cas/' credit 10s 4  # T = 20, unpinned
run "$ONE" '^beams/(build.*/threads:1/|gather/)' beams-1
run "$ALL" '^beams/build.*/threads:all/' beams-all
run "$ONE" '^lookup/(point|ball)/' sppm-lookup
run "$ONE" '^build/sppm/.*/threads:1/' sppm-build-1
export CSK_BENCH_SPPM_DIR=<dumps>  # optional
run "$ONE" '^sppm/.*/(point|ball|build/.*/threads:1)/' sppm-dumps-1
run "$ALL" '^sppm/.*/build/.*/threads:all/' sppm-dumps-all
export CSK_BENCH_FOG=<file>  # optional: cskref fog --dump <file>
abba "$ONE" '^gather_ray/lib/' '^gather_ray/boxes/' gather-ray
run "$ONE" '^gather_ray/build/' gather-ray-build
```

`build-all` includes `build/sppm/*`, on both backends, and `sppm-build-1` the task-grain
builds.

Under `$ONE` the Q17 benchmarks have no threaded variant. A lookup map is built once and
reused for every benchmark that reads it, which relies on the benchmarks running in
registration order, so do not pass `--benchmark_enable_random_interleaving`.
google-benchmark holds a threaded benchmark's minimum time against its threads' times
summed and aims at 1.4 times it (1.10 `benchmark_runner.cc`), so a repetition lasts at
least min_time / T, about 1.4 min_time / T. `q17-all` therefore scales both times by
T = 12, for at least 0.5 s a repetition, and `credit` by T = 20, a thread a CPU. The
discarded `q17-all-soak` and `credit-soak` runs heat the package first. An A1 that starts
cooler than the runs after it (44-65 °C at M1, against 100 °C) runs its first minute at a
higher clock, a step that ABBA does not cancel.

M1's results, and the SPPM cases' at 0.2, are in [BASELINE.md](BASELINE.md).
