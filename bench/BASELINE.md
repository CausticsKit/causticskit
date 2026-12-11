# Microbenchmark baseline

The first measurement of the CPU runtime and core (PLAN.md 9 and 11), and the data for
Q17 (PLAN.md 12). Measured on 2026-12-02 at m1-bench d9e86c2: m1 at 1748eb7 plus the
microbench at 329b9a0. M8 removed the `build/mrs`, `lookup/pick/mrs` and `q17`
benchmarks.

**Every section but the last measured M1's code and has not been rerun at 0.2.** 0.2
changed the walk (the root box and walk cuts) and the build (the build grain, and all
threads splitting the top two levels; PLAN.md 5), so the `build/lib`, `lookup/pick`,
`lookup/gather` and `q17/*/split` numbers predate them. `src/guiding.cpp` and
`src/beam_map.cpp` have not changed since. The last section,
[SPPM at 0.2](#sppm-at-02), measured the SPPM cases on 2026-12-03.

- **Q17: the split layout is faster in every case measured.** On one thread a lookup
  takes 0.81-0.91 of the interleaved layout's time (geomean 0.87): 9-12% less at 100K
  photons, 13-15% less for a pick and 17-19% less for a gather at 1M. On twelve threads
  the split is also faster in every case and in every single run, by roughly 7-21%, but
  single runs' ratios spread by up to ±9%: the package ran at its 100 °C limit, and one
  run started cold. The CPU condition for adopting the split ("no slower") is met; M3's
  GPU ABBA is still to come.
- **Library against mr-sanders.** A pick takes 0.87-0.91 of `photon_query`'s time. A
  timed Knn build takes 0.93-0.95 of the reference's time, and a Knn build 0.98 at 10K
  and 100K photons. **Regression: a Knn build of 1M photons takes 1.019 (caustic) and
  1.025 (uniform) of the reference's time, 29 and 40 ms more.** The likely cause is the
  serial payload permute that the split layout adds to the build, measured below at
  95 ms.
- **Before v0.1** (below) replaced the permute with a parallel gather. That
  closed the regression (0.982 and 0.984 at 1M) and made the builds up to 2.7 times
  faster on twelve threads, with one 10K case 1% slower. At the default thread count,
  `cskref c1` no longer uses 2.6 times the CPU time of one thread. A rerun found Q17's
  one-thread margin at 1M varying between processes by several points; the split still
  won every run.
- **SPPM at 0.2** (the last section) times the library's side of the pbrt-v4 fork's two
  library styles, on synthetic iterations and on iterations the fork dumped. All threads
  build 2.6-5.5 times faster than one, a pbrt-like pool takes 0.96-1.16 of the default
  backend's time, and a one-thread build task of 512 deposits takes 32-35 µs.

## Method

bench/README.md's protocol as it stood at M1, run by one script (52 minutes, with nothing
else running), and then its twelve-thread Q17 ABBA again with longer repetitions (13
minutes). README now runs that second form, after a soak.

- Build: gcc 16.2.1 with `-DCMAKE_BUILD_TYPE=Release -DCAUSTICSKIT_BUILD_BENCHMARKS=ON`:
  `-O3 -DNDEBUG` plus the project's `-ffp-contract=off -fno-math-errno`, the static
  runtime, google-benchmark 1.10.0 (fetched), oneTBB 2023.2 and Embree 4.4.1. Warnings
  were not errors. At `-O3`, gcc 16 reports a false `-Wmaybe-uninitialized` in
  tests/test_core.cpp (`beam::Hit h`); the bench itself builds without warnings.
- Every run is its own process. One-thread runs are pinned to CPU 4 (a P-core,
  `taskset -c 4`) and all-thread runs to the six P-cores and their SMT siblings
  (`taskset -c 0-11`). Each benchmark runs 10 repetitions of at least 0.5 s after 0.2 s
  of warm-up.
- The A/B pairs run in ABBA order. A cell gives the median of the 20 repetitions of A1
  and A2, or of B1 and B2. A ratio is A's median over B's, so below 1 means A is faster.
  The bracket after it is the range of the four ratios between single runs' medians
  (A1/B1, A1/B2, A2/B1, A2/B2).
- Spread: the coefficient of variation of single repetitions is at most 1.1% (median
  0.4%) in the one-thread A/B pairs, and at most 2.5% in the other one-thread runs (the
  1M Global and Deposited builds and the smallest guide build). In the twelve-thread
  builds it is at most 3.6%.
- google-benchmark counts a threaded benchmark's minimum time over all its threads'
  times added together, and aims at 1.4 times it (1.10 `benchmark_runner.cc`), so a
  twelve-thread Q17 repetition lasted only about 60 ms (42-70 ms, from iterations over
  items per second). Those runs were repeated in ABBA order, with no soak, with
  `--benchmark_min_time=6s --benchmark_min_warmup_time=2.4`, which README's `q17-all`
  line now passes: a repetition lasted 0.50-0.86 s (median 0.70 s). Both sets are
  reported, as the 60 ms set and the 0.7 s set.

The raw JSON is not kept in the repository.

## Machine

| | |
|---|---|
| Machine | Dell XPS 15 9530 laptop, 32 GB |
| CPU | Intel Core i7-13700H (family 6, model 186, microcode 0x4122). 6 P-cores, CPUs 0-11 with SMT (5.0 GHz maximum on CPUs 4-7, 4.8 GHz on the rest); 8 E-cores, CPUs 12-19 (3.7 GHz) |
| Caches | 48 KiB L1d and 1.25 MiB L2 per P-core; 24 MiB shared L3 |
| OS | Arch Linux, kernel 7.2.14-arch1-1 (PREEMPT_DYNAMIC); transparent huge pages `always` |
| Power | On AC (USB-C), battery full and not charging. intel_pstate active with HWP, governor `powersave`, EPP `balance_performance`, turbo on, platform profile `balanced` |
| Load | A GNOME session with an editor and a browser open but idle; load average below 1.5 at the start |
| Thermal | One-thread runs: package 49-68 °C, except 59-85 °C for `build-1` and 63-82 °C for `gather`, each run right after a twelve-thread phase. CPU 4 at 3.6-3.8 GHz (mostly 3.8), never 5.0 GHz, probably the balanced profile's cap. Twelve-thread runs: package up to 100 °C, its limit. The P-cores ran at 3.3-3.8 GHz through the 60 ms set. In the 0.7 s set they ran at 3.4-3.8 GHz for A1's first minute, from cold, and at 2.9-3.8 GHz (mostly 3.1-3.6) after it |

## Q17: split against interleaved

These are `q17/*/split/*` against `q17/*/interleaved/*`: the same tree, queries and code
in both, so only the layout differs (bench/README.md). The first table is one lookup on
one thread:

| Input | Density | Pick: split | Pick: interleaved | Split/interleaved | Gather: split | Gather: interleaved | Split/interleaved |
|---|---|---|---|---|---|---|---|
| caustic 100K | 8 | 1096 ns | 1209 ns | 0.907 (0.906-0.908) | 1031 ns | 1146 ns | 0.899 (0.898-0.900) |
| caustic 100K | 32 | 1809 ns | 2013 ns | 0.898 (0.898-0.899) | 1680 ns | 1865 ns | 0.901 (0.900-0.901) |
| caustic 100K | 128 | 3843 ns | 4203 ns | 0.914 (0.913-0.915) | 3461 ns | 3801 ns | 0.911 (0.911-0.911) |
| caustic 1M | 8 | 1548 ns | 1806 ns | 0.857 (0.849-0.859) | 1429 ns | 1757 ns | 0.813 (0.810-0.816) |
| caustic 1M | 32 | 2388 ns | 2812 ns | 0.849 (0.845-0.855) | 2236 ns | 2706 ns | 0.826 (0.821-0.828) |
| caustic 1M | 128 | 4721 ns | 5441 ns | 0.868 (0.855-0.874) | 4244 ns | 5139 ns | 0.826 (0.820-0.826) |
| uniform 100K | 8 | 1002 ns | 1119 ns | 0.896 (0.895-0.896) | 934 ns | 1057 ns | 0.883 (0.883-0.884) |
| uniform 100K | 32 | 1643 ns | 1827 ns | 0.899 (0.899-0.900) | 1508 ns | 1680 ns | 0.898 (0.897-0.898) |
| uniform 100K | 128 | 3403 ns | 3725 ns | 0.914 (0.913-0.915) | 3007 ns | 3339 ns | 0.901 (0.900-0.901) |
| uniform 1M | 8 | 1514 ns | 1776 ns | 0.852 (0.843-0.857) | 1403 ns | 1731 ns | 0.811 (0.802-0.813) |
| uniform 1M | 32 | 2345 ns | 2752 ns | 0.852 (0.844-0.855) | 2181 ns | 2647 ns | 0.824 (0.819-0.825) |
| uniform 1M | 128 | 4597 ns | 5299 ns | 0.868 (0.856-0.872) | 4114 ns | 4993 ns | 0.824 (0.819-0.825) |

The second is twelve threads. The split layout's lookups per second over all threads, and
the split/interleaved time ratio with its bracket, come from the 60 ms set, made by
README's `q17-all` line as it stood at M1 (min_time 0.5 s, warm-up 0.2 s). The 0.7 s set
gives lookups per second 1-12% lower. Its ratios are A1's median and then A2's, each over
B1 and B2 pooled, because its A1 started cold (below):

| Input | Density | Pick: split | Split/interleaved | 0.7 s: A1, A2 | Gather: split | Split/interleaved | 0.7 s: A1, A2 |
|---|---|---|---|---|---|---|---|
| caustic 100K | 8 | 8.34 M/s | 0.919 (0.878-0.974) | 0.762, 0.899 | 9.02 M/s | 0.905 (0.855-0.983) | 0.768, 0.900 |
| caustic 100K | 32 | 5.08 M/s | 0.907 (0.850-1.000) | 0.787, 0.900 | 5.39 M/s | 0.926 (0.832-0.979) | 0.814, 0.898 |
| caustic 100K | 128 | 2.39 M/s | 0.919 (0.890-0.981) | 0.845, 0.915 | 2.60 M/s | 0.919 (0.852-0.996) | 0.861, 0.915 |
| caustic 1M | 8 | 6.77 M/s | 0.835 (0.809-0.877) | 0.857, 0.859 | 7.38 M/s | 0.788 (0.770-0.815) | 0.861, 0.831 |
| caustic 1M | 32 | 4.14 M/s | 0.859 (0.814-0.884) | 0.910, 0.878 | 4.45 M/s | 0.831 (0.804-0.854) | 0.892, 0.843 |
| caustic 1M | 128 | 2.04 M/s | 0.883 (0.860-0.893) | 0.927, 0.903 | 2.22 M/s | 0.866 (0.822-0.878) | 0.905, 0.882 |
| uniform 100K | 8 | 9.31 M/s | 0.890 (0.827-0.946) | 0.923, 0.894 | 9.92 M/s | 0.860 (0.814-0.950) | 0.913, 0.891 |
| uniform 100K | 32 | 5.55 M/s | 0.884 (0.822-0.969) | 0.928, 0.904 | 5.84 M/s | 0.917 (0.853-0.961) | 0.921, 0.902 |
| uniform 100K | 128 | 2.66 M/s | 0.918 (0.872-0.995) | 0.949, 0.928 | 2.92 M/s | 0.919 (0.842-0.969) | 0.932, 0.911 |
| uniform 1M | 8 | 6.92 M/s | 0.832 (0.807-0.834) | 0.870, 0.851 | 7.40 M/s | 0.798 (0.777-0.804) | 0.830, 0.817 |
| uniform 1M | 32 | 4.18 M/s | 0.869 (0.860-0.878) | 0.892, 0.880 | 4.46 M/s | 0.848 (0.823-0.857) | 0.858, 0.847 |
| uniform 1M | 128 | 2.08 M/s | 0.865 (0.848-0.878) | 0.903, 0.893 | 2.26 M/s | 0.868 (0.838-0.878) | 0.884, 0.869 |

**Conclusion: the split layout is faster.** It wins all 24 one-thread cases and all 48
twelve-thread ones. None of their 288 pairs of single runs favours the interleaved
layout; the closest is 0.9998.

- One thread: split/interleaved has a geomean of 0.870 (range 0.811-0.914), with brackets
  under 2% wide.
  - At 100K photons the split saves 9-12% (pick geomean 0.905, gather 0.899). Both
    arrays fit in L3 there (2.3 MiB of nodes against 5.3 MiB of records), so the split
    wins by touching fewer cache lines a node.
  - At 1M it saves more (pick 0.858, gather 0.821). There the nodes (22.9 MiB) roughly
    fit the 24 MiB L3 and the 56 B records (53.4 MiB) do not. A later rerun found this
    margin varying between processes by several points (Before v0.1, below).
- Twelve threads: the geomean is 0.875 (0.788-0.926) in the 60 ms set.
  - The 0.7 s set's A1 started on a cold package, 44 °C after 2.5 minutes idle. Its first
    six benchmarks (caustic 100K) ran at 3.4-3.8 GHz and the rest of the set mostly at
    3.1-3.6 GHz with the package at 100 °C. ABBA cancels only drift that is linear in
    time, and this was a step: A2/A1 reaches 1.18 while B2/B1 stays within 0.985-1.002.
    Pooled with A2, A1 pulls the caustic 100K ratios 1-7 points toward the split (pick
    at density 8: 0.831 pooled, 0.762 from A1, 0.899 from A2). From caustic 1M on it
    pulls them 0-3 points the other way. A2 alone, with no cold start, has a geomean of
    0.883 (0.817-0.928) and saves 9-10% at caustic 100K, as on one thread.
  - The 60 ms set drifted too (A2/A1 1.02-1.13). Its brackets reach ±8-9% (0.850-1.000
    at caustic 100K, density 32), against under 1% on one thread. So on twelve threads
    the split is faster in every run, but its margin is known only to about ±9%.
- Q17's rule adopts the split on the CPU if its walk is no slower. It is 9-19% faster on
  one thread and faster on twelve. The rule's GPU half waits for M3.

## Library against mr-sanders

The reference runs serially, so builds are compared on one thread. Builds include the
join and the freeing of the blocks (bench/README.md).

| Policy | Input | n | Library | mr-sanders | Library/mr-sanders |
|---|---|---|---|---|---|
| `knn` | caustic | 10K | 14.05 ms | 14.28 ms | 0.984 (0.983-0.984) |
| `knn` | caustic | 100K | 147.4 ms | 149.8 ms | 0.984 (0.983-0.984) |
| `knn` | caustic | 1M | 1600 ms | 1571 ms | **1.019** (1.017-1.019) |
| `knn` | uniform | 10K | 13.91 ms | 14.11 ms | 0.986 (0.985-0.986) |
| `knn` | uniform | 100K | 145.2 ms | 147.8 ms | 0.982 (0.982-0.982) |
| `knn` | uniform | 1M | 1610 ms | 1570 ms | **1.025** (1.024-1.026) |
| `timed_knn` | caustic | 10K | 36.43 ms | 38.28 ms | 0.952 (0.951-0.952) |
| `timed_knn` | caustic | 100K | 417.7 ms | 442.3 ms | 0.944 (0.944-0.945) |
| `timed_knn` | caustic | 1M | 6681 ms | 7018 ms | 0.952 (0.952-0.952) |
| `timed_knn` | uniform | 10K | 38.01 ms | 40.32 ms | 0.943 (0.943-0.943) |
| `timed_knn` | uniform | 100K | 442.3 ms | 473.2 ms | 0.935 (0.935-0.935) |
| `timed_knn` | uniform | 1M | 7246 ms | 7677 ms | 0.944 (0.943-0.944) |

| Input | Density | Library pick | `photon_query` | Library/mr-sanders |
|---|---|---|---|---|
| caustic 100K | 8 | 1089 ns | 1226 ns | 0.888 (0.887-0.888) |
| caustic 100K | 32 | 1815 ns | 2033 ns | 0.893 (0.892-0.893) |
| caustic 100K | 128 | 3855 ns | 4239 ns | 0.910 (0.909-0.910) |
| caustic 1M | 8 | 1522 ns | 1739 ns | 0.875 (0.875-0.876) |
| caustic 1M | 32 | 2367 ns | 2669 ns | 0.887 (0.887-0.887) |
| caustic 1M | 128 | 4686 ns | 5215 ns | 0.898 (0.896-0.900) |
| uniform 100K | 8 | 993 ns | 1136 ns | 0.875 (0.874-0.875) |
| uniform 100K | 32 | 1643 ns | 1844 ns | 0.891 (0.890-0.892) |
| uniform 100K | 128 | 3420 ns | 3766 ns | 0.908 (0.907-0.908) |
| uniform 1M | 8 | 1484 ns | 1709 ns | 0.868 (0.868-0.869) |
| uniform 1M | 32 | 2312 ns | 2612 ns | 0.885 (0.884-0.886) |
| uniform 1M | 128 | 4548 ns | 5081 ns | 0.895 (0.894-0.897) |

- **Picks** take 0.87-0.91 of the reference's time. Most of the gain is the layout.
  Q17's interleaved pick, which is the library's code on mr-sanders' records, comes
  within -1.5% to +5.4% of `photon_query` (from different runs, so not paired).
- **Timed Knn builds** take 0.93-0.95 of the reference's time.
- **Knn builds** take 0.98 at 10K and 100K.
- **Regression: Knn builds at 1M** take 1.019 and 1.025 of the reference's time. The
  brackets are tight and the CV is at most 0.4%.
  - The likely cause is the payload permute. After the tree is built, the split layout
    permutes the payload into tree order (src/photon_map.cpp `permute`), a serial pass
    that mr-sanders does not need because its `nth_element` moves whole records.
  - Timed alone, the permute costs 95 ms at 1M and 1.8 ms at 100K. That timing used a
    scratch copy of `permute`, the 1M caustic tree's permutation and the same pinning.
    Following the permutation's cycles reads 32 MB of 32 B records at random, beyond the
    L3.
  - The library's Deposited build runs every step except the radius search and takes
    268 ms at 1M. A scratch harness, with the same deposits and pinning but its own
    binary, timed mr-sanders' build at 21 ms to join, 184 to split, 1403 for the radius
    search and 3.5 for reach: 1612 ms, 41 ms more than the bench's 1571 ms.
  - So the library's other steps take 58 ms more than mr-sanders' (268 against 210 ms).
    Its radius search takes about 1332 ms (1600 - 268), against 1361 ms in mr-sanders
    if all of the harness's excess lies in its search, or the 1403 ms it measured if
    none does. The faster search over 24 B nodes therefore saves roughly 30-70 ms at 1M.
    Only the low end matches the measured 29 ms regression, so this split into phases is
    rough. At 100K the permute is small and the library comes out ahead.
- The same serial permute probably also limits the twelve-thread Global and Deposited
  builds at 1M, which are only 2.0× faster than one thread against 2.5× at 100K (table
  below). Whether and how to shorten it is an open question for M6, and this baseline
  changes nothing. For example, an out-of-place gather would parallelize but needs a
  second payload array during the build. Before v0.1 (below) makes that change and
  confirms both effects of the permute.

## The rest

Builds by radius policy, in ms. Each cell gives one thread / twelve threads. One-thread
`knn` and `timed_knn` are the library's ABBA medians above.

| Input | n | `knn` | `timed_knn` | `global` | `deposited` |
|---|---|---|---|---|---|
| caustic | 10K | 14.05 / 3.197 | 36.43 / 7.21 | 1.229 / 1.246 | 1.229 / 1.247 |
| caustic | 100K | 147.4 / 21.42 | 417.7 / 52.53 | 16.3 / 6.506 | 16.28 / 6.502 |
| caustic | 1M | 1600 / 296.4 | 6681 / 818.8 | 268.4 / 134.1 | 268.1 / 135 |
| uniform | 10K | 13.91 / 3.219 | 38.01 / 6.533 | 1.252 / 1.264 | 1.252 / 1.267 |
| uniform | 100K | 145.2 / 21.03 | 442.3 / 54.54 | 16.24 / 6.339 | 16.24 / 6.318 |
| uniform | 1M | 1610 / 276 | 7246 / 920.8 | 278.5 / 136 | 278.7 / 139.2 |

A tree under 16K photons is built in one task (mr-sanders' `kSerialRange`), so at 10K
only the Knn searches gain from threads.

Library lookups on one thread. Found is the mean number of photons in a query's kernel.
Pick comes from the ABBA above.

| Input | Density | Found | Pick | Gather | Gather (kNN) |
|---|---|---|---|---|---|
| caustic 100K | 8 | 8.0 | 1089 ns | 1026 ns | 1026 ns |
| caustic 100K | 32 | 32.0 | 1815 ns | 1696 ns | 2538 ns |
| caustic 100K | 128 | 128.0 | 3855 ns | 3513 ns | 8674 ns |
| caustic 1M | 8 | 8.0 | 1522 ns | 1440 ns | 1485 ns |
| caustic 1M | 32 | 32.0 | 2367 ns | 2230 ns | 3182 ns |
| caustic 1M | 128 | 128.0 | 4686 ns | 4389 ns | 9841 ns |
| uniform 100K | 8 | 8.0 | 993 ns | 934 ns | 1021 ns |
| uniform 100K | 32 | 32.0 | 1643 ns | 1514 ns | 2532 ns |
| uniform 100K | 128 | 127.9 | 3420 ns | 3066 ns | 8655 ns |
| uniform 1M | 8 | 8.0 | 1484 ns | 1411 ns | 1482 ns |
| uniform 1M | 32 | 32.0 | 2312 ns | 2175 ns | 3205 ns |
| uniform 1M | 128 | 128.0 | 4548 ns | 4263 ns | 10060 ns |

The Pairs guide on one thread, with 256 cells a pair:

| Lights | Casters | Build | Update | Sample |
|---|---|---|---|---|
| 2 | 8 | 0.0846 ms | 0.0771 ms | 63.1 ns |
| 8 | 64 | 3.836 ms | 2.484 ms | 99.0 ns |
| 16 | 256 | 34.09 ms | 19.92 ms | 134.4 ns |

Beams. Embree builds 10K beams no faster on twelve threads.

| n | Build, 1 thread | Build, 12 threads | Gather | Beams a window meets |
|---|---|---|---|---|
| 10K | 4.262 ms | 4.103 ms | 4.221 µs | 14.3 |
| 100K | 46.82 ms | 6.626 ms | 40.92 µs | 139.4 |

## Before v0.1

M1's finishing work, measured on 2026-12-02 from 17:26 to 18:59: m1 at 6f59cf6 (before,
whose library is the code measured above) against m1-finish at 3f3884e (after). Two of
its changes touch the build. c1daeb2 gathers the payload into tree order out of place and
in parallel, where M1 permuted it in place on one thread. efdaabf and d7aa2a5 run the
copies and fills of up to 2^14 deposits (mr-sanders' `kSerialRange`), and the tree's
root range, on the calling thread. The maps are bitwise identical to before's: a scratch
hash of nodes, records and times matched for Knn, timed Knn, Global and Deposited at
4.4K, 100K and 1M. `cskref c1` printed the same output in all 16 runs.

- **The 1M Knn regression is closed, so the permute was its cause.** A 1M Knn build
  takes 0.982 (caustic) and 0.984 (uniform) of mr-sanders' time, against 1.024 and 1.021
  before. The library's own build went from 1611 to 1534 ms.
- **Builds got faster, most on twelve threads.** At 1M, Global and Deposited take
  0.71-0.72 of before's time on one thread and 0.37-0.39 on twelve, where they now scale
  3.8× instead of 2.0×. Knn takes 0.95-0.96 and 0.70-0.74, and timed Knn 0.985-0.986
  and 0.90-0.91. At 100K, Global and Deposited take 0.93 and 0.74-0.76.
- **Nothing got slower beyond the 1% floor below**, except Deposited at caustic 10K on
  one thread, at 1.010. Its repetitions are bimodal after the change, in both runs: 4
  of 10 at Global's 1.197 ms and 6 at 1.245 ms. Afterwards the two 10K caustic builds
  were run alone in three processes a side, with 20 repetitions each. Deposited then
  took 0.977 of before's time, with all 60 repetitions fast, and Global showed the slow
  mode in 8 of 60; before's binary never did. So after's 10K builds have a slow mode,
  about 4% slower, that some processes and repetitions hit and others do not. Its cause
  was not found.
- **`cskref c1` no longer burns CPU at the default thread count.** User time fell from
  23.8 to 10.8 s and sys from 5.70 to 0.49 s, with wall time 11.55 → 11.28 s. That is now
  the same as on one thread. On one thread only sys moved, 0.41 → 0.48 s: 9 µs over each
  of C1's 8192 builds, not investigated.
- **Lookups did not move beyond the noise between processes.**

### Method

- Both trees were built alike: gcc 16.2.1 with `-DCMAKE_BUILD_TYPE=Release
  -DCAUSTICSKIT_BUILD_BENCHMARKS=ON`, examples on, tests off, and google-benchmark
  1.10.0 from one source tree for both. The flags are as above.
- README's `run()`, with its pinning. Every A/B pair ran in ABBA order, each run in its
  own process.
  - One-thread builds (`^build/lib/.*/threads:1/` and `^build/mrs/`): four arms in a
    palindrome, so that every pair among them is in ABBA order. The arms were before's
    library, after's library, after's mr-sanders and before's mr-sanders, then the same
    four in reverse.
  - Lookups (`^(lookup/(pick|gather)/lib|q17/[a-z]+/(split|interleaved))/`): 5
    repetitions a run.
  - Twelve-thread builds (`^build/lib/.*/threads:all/`): ABBA after a discarded soak
    run.
  - `cskref c1` at its default of 16 seeds, timed with bash `time`, before and after in
    ABBA order twice (four runs a side). One thread is `taskset -c 4`: cskref takes no
    thread count, and its default TBB arena follows the affinity mask (user + sys equals
    wall). The default thread count is unpinned, on all 20 CPUs.
- Machine and power as above. The package ran at 47-77 °C in the one-thread runs, with
  bursts of other activity of a few seconds on other cores reaching 89 °C. CPU 4 ran
  mostly at 3.8 GHz. The twelve-thread runs reached 100 °C. The load average stayed
  under 2.9 outside the twelve-thread runs.
- The floor: mr-sanders' code, the same in both binaries, took 0.990-0.999 of its before
  time in after's binary, with every single-run ratio below 1. So a difference under
  about 1% between the binaries may be layout rather than code. The CV of single
  repetitions was at most 1.0% (median 0.3%) in the one-thread Knn arms, 3.7% in the
  one-thread Global and Deposited builds, and 4.5% (median 0.55%) on twelve threads.

### Tables

The library against mr-sanders, on one thread. Each binary's library is compared with
its own mr-sanders build, and the last column is the floor:

| Policy | Input | n | Library, ms | Library/mr-sanders, before | after | Library after/before | mr-sanders after/before |
|---|---|---|---|---|---|---|---|
| `knn` | caustic | 10K | 14.05 → 14.07 | 0.983 (0.982-0.983) | 0.992 (0.991-0.992) | 1.001 (1.000-1.001) | 0.992 (0.991-0.992) |
| `knn` | caustic | 100K | 147.5 → 146.2 | 0.978 (0.978-0.986) | 0.979 (0.978-0.981) | 0.991 (0.983-0.992) | 0.990 (0.988-0.992) |
| `knn` | caustic | 1M | 1611 → 1534 | **1.024** (1.023-1.027) | **0.982** (0.981-0.982) | 0.952 (0.949-0.953) | 0.993 (0.993-0.994) |
| `knn` | uniform | 10K | 13.93 → 13.93 | 0.986 (0.984-0.988) | 0.993 (0.992-0.994) | 1.000 (1.000-1.003) | 0.993 (0.993-0.995) |
| `knn` | uniform | 100K | 145.7 → 144.3 | 0.982 (0.977-0.987) | 0.978 (0.977-0.980) | 0.990 (0.988-0.995) | 0.994 (0.992-0.998) |
| `knn` | uniform | 1M | 1604 → 1537 | **1.021** (1.019-1.026) | **0.984** (0.981-0.996) | 0.959 (0.951-0.973) | 0.995 (0.994-0.995) |
| `timed_knn` | caustic | 10K | 36.43 → 36.52 | 0.950 (0.949-0.956) | 0.958 (0.957-0.959) | 1.002 (0.995-1.003) | 0.993 (0.992-0.994) |
| `timed_knn` | caustic | 100K | 417.7 → 417.7 | 0.939 (0.939-0.940) | 0.944 (0.943-0.945) | 1.000 (0.999-1.001) | 0.995 (0.994-0.995) |
| `timed_knn` | caustic | 1M | 6694 → 6600 | 0.957 (0.955-0.958) | 0.946 (0.946-0.947) | 0.986 (0.985-0.988) | 0.997 (0.997-0.997) |
| `timed_knn` | uniform | 10K | 38.1 → 38.08 | 0.943 (0.941-0.944) | 0.947 (0.946-0.948) | 1.000 (0.999-1.002) | 0.995 (0.994-0.997) |
| `timed_knn` | uniform | 100K | 442.5 → 443 | 0.932 (0.931-0.934) | 0.936 (0.933-0.940) | 1.001 (0.997-1.005) | 0.996 (0.995-0.999) |
| `timed_knn` | uniform | 1M | 7246 → 7139 | 0.946 (0.945-0.948) | 0.933 (0.932-0.933) | 0.985 (0.983-0.986) | 0.999 (0.999-1.000) |

At 10K, Knn's library/mr-sanders ratio rose from 0.983-0.986 to 0.992-0.993 only
because mr-sanders' build ran faster in after's binary. The library's build did not
change (1.000-1.001).

Builds by policy, before → after, with after/before ratios:

| Policy | Input | n | 1 thread, ms | After/before | 12 threads, ms | After/before | Speedup over 1 thread |
|---|---|---|---|---|---|---|---|
| `global` | caustic | 10K | 1.23 → 1.199 | 0.975 (0.972-0.977) | 1.242 → 1.244 | 1.001 (1.000-1.002) | 1.0× → 1.0× |
| `global` | caustic | 100K | 16.3 → 15.1 | 0.926 (0.914-0.929) | 6.508 → 4.817 | 0.740 (0.739-0.743) | 2.5× → 3.1× |
| `global` | caustic | 1M | 265.2 → 190.6 | 0.719 (0.718-0.721) | 134.7 → 49.87 | 0.370 (0.367-0.372) | 2.0× → 3.8× |
| `global` | uniform | 10K | 1.254 → 1.218 | 0.971 (0.970-0.973) | 1.269 → 1.213 | 0.956 (0.956-0.959) | 1.0× → 1.0× |
| `global` | uniform | 100K | 16.32 → 15.28 | 0.936 (0.925-0.956) | 6.221 → 4.721 | 0.759 (0.736-0.763) | 2.6× → 3.2× |
| `global` | uniform | 1M | 267.7 → 189.8 | 0.709 (0.700-0.731) | 129.4 → 50.32 | 0.389 (0.388-0.397) | 2.1× → 3.8× |
| `deposited` | caustic | 10K | 1.23 → 1.243 | 1.010 (1.010-1.013) | 1.244 → 1.243 | 0.999 (0.999-1.001) | 1.0× → 1.0× |
| `deposited` | caustic | 100K | 16.27 → 15.1 | 0.928 (0.920-0.932) | 6.511 → 4.825 | 0.741 (0.739-0.743) | 2.5× → 3.1× |
| `deposited` | caustic | 1M | 265.1 → 190.6 | 0.719 (0.718-0.722) | 130 → 49.87 | 0.384 (0.373-0.390) | 2.0× → 3.8× |
| `deposited` | uniform | 10K | 1.253 → 1.218 | 0.972 (0.971-0.973) | 1.266 → 1.214 | 0.959 (0.958-0.959) | 1.0× → 1.0× |
| `deposited` | uniform | 100K | 16.3 → 15.09 | 0.926 (0.912-0.933) | 6.187 → 4.716 | 0.762 (0.760-0.764) | 2.6× → 3.2× |
| `deposited` | uniform | 1M | 268.6 → 189.6 | 0.706 (0.685-0.729) | 128.7 → 50.28 | 0.391 (0.389-0.393) | 2.1× → 3.8× |
| `knn` | caustic | 10K | 14.05 → 14.07 | 1.001 (1.000-1.001) | 3.196 → 3.136 | 0.981 (0.979-0.984) | 4.4× → 4.5× |
| `knn` | caustic | 100K | 147.5 → 146.2 | 0.991 (0.983-0.992) | 21.44 → 19.73 | 0.920 (0.918-0.921) | 6.9× → 7.4× |
| `knn` | caustic | 1M | 1611 → 1534 | 0.952 (0.949-0.953) | 285.2 → 200.4 | 0.703 (0.700-0.703) | 5.6× → 7.7× |
| `knn` | uniform | 10K | 13.93 → 13.93 | 1.000 (1.000-1.003) | 3.216 → 3.146 | 0.978 (0.977-0.979) | 4.3× → 4.4× |
| `knn` | uniform | 100K | 145.7 → 144.3 | 0.990 (0.988-0.995) | 20.91 → 19.44 | 0.929 (0.927-0.935) | 7.0× → 7.4× |
| `knn` | uniform | 1M | 1604 → 1537 | 0.959 (0.951-0.973) | 271.9 → 201.6 | 0.741 (0.736-0.746) | 5.9× → 7.6× |
| `timed_knn` | caustic | 10K | 36.43 → 36.52 | 1.002 (0.995-1.003) | 7.197 → 7.188 | 0.999 (0.997-0.999) | 5.1× → 5.1× |
| `timed_knn` | caustic | 100K | 417.7 → 417.7 | 1.000 (0.999-1.001) | 52.31 → 51.03 | 0.976 (0.974-0.976) | 8.0× → 8.2× |
| `timed_knn` | caustic | 1M | 6694 → 6600 | 0.986 (0.985-0.988) | 840.1 → 754.2 | 0.898 (0.880-0.919) | 8.0× → 8.8× |
| `timed_knn` | uniform | 10K | 38.1 → 38.08 | 1.000 (0.999-1.002) | 6.515 → 6.456 | 0.991 (0.990-0.992) | 5.8× → 5.9× |
| `timed_knn` | uniform | 100K | 442.5 → 443 | 1.001 (0.997-1.005) | 54.66 → 53.72 | 0.983 (0.976-0.985) | 8.1× → 8.2× |
| `timed_knn` | uniform | 1M | 7246 → 7139 | 0.985 (0.983-0.986) | 910.5 → 827.3 | 0.909 (0.902-0.919) | 8.0× → 8.6× |

`cskref c1`: the median of four runs, with their range:

| `cskref c1` (16 seeds) | Wall | User | Sys |
|---|---|---|---|
| One thread, before | 11.30 s (11.29-11.30) | 10.86 s (10.83-10.89) | 0.41 s (0.38-0.44) |
| One thread, after | 11.27 s (11.25-11.27) | 10.76 s (10.73-10.79) | 0.48 s (0.45-0.52) |
| Default threads, before | 11.55 s (11.52-11.63) | 23.78 s (21.62-24.87) | 5.70 s (5.32-5.98) |
| Default threads, after | 11.28 s (11.26-11.29) | 10.77 s (10.74-10.79) | 0.49 s (0.46-0.50) |

cskref traces its photons on the calling thread, so its only parallel work is the
library's builds, of about 4.4K deposits each in C1. Before, each build woke the
arena's workers for a few tiny tasks. That cost 2.6 times the CPU time of one thread
(user + sys, 29.5 s against 11.3 s) for no gain in wall time.

Lookups on one thread, after/before. Each range covers the three densities and both
inputs:

| Lookup | After/before at 100K | at 1M | Single runs' range |
|---|---|---|---|
| `lookup/pick/lib` | 0.997-1.012 | 1.007-1.025 | 0.993-1.045 |
| `lookup/gather/lib` | 0.992-1.003 | 0.996-1.027 | 0.971-1.044 |
| `q17/pick/split` | 1.003-1.017 | 1.008-1.034 | 0.992-1.044 |
| `q17/pick/interleaved` | 0.989-1.003 | 0.984-1.032 | 0.963-1.078 |
| `q17/gather/split` | 0.997-1.009 | 1.003-1.018 | 0.988-1.030 |
| `q17/gather/interleaved` | 0.998-1.009 | 0.987-1.028 | 0.974-1.101 |

The lookup code did not change, and the maps are identical. At 100K two runs of one
binary agree within 1.6% (median 0.5%), and every ratio lies within 0.989-1.017. At 1M
they differ by up to 7.8% (median 1.2%). Also, a process's 1M benchmarks on one map
move together, so each kind's 1M ratios rest on about four independent draws. Their
0.984-1.034 is within that noise, although the split layout's 1M picks all lie above
1.

**Q17's 1M margin varies between processes.** In the lookup runs above, which hold both
layouts in one process, the interleaved layout's 1M lookups took 0.93-0.97 of M1's time
in both binaries, while the split's took 0.99-1.02 of M1's. So README's one-thread Q17
ABBA was rerun at 1M with before's binary (18:51-18:59, right after the twelve-thread
runs, package 60-77 °C). It gave split/interleaved 0.745-0.887 against M1's
0.811-0.868. Its brackets span up to 0.716-0.964, and two runs of one layout differ by
up to 10% where M1's agreed within 2%. Every single-run ratio still favours the split,
so Q17's answer stands, but its one-thread margin at 1M is known only to about ±7
points. At 100K the lookups agree with M1 within 2%. The likely cause is where each
process's 24-56 MB arrays land in memory (transparent huge pages `always`, defrag
`madvise`); this was not tested.

## SPPM at 0.2

Measured on 2026-12-03 from 07:03 to 07:20 EST at m1b2 a55d6fe, whose code under
`include/` and `src/` differs from 8cb20ff's only in comments. These are README's
`sppm-lookup`, `sppm-build-1` and `sppm-dumps-1` runs, and the SPPM half of `build-all`
(`^build/sppm/.*/threads:all/`, both backends). `sppm-dumps-all` and the runs of the
sections above did not fit in the session.

### Method

- Built as M1's bench (Method, above), with tests and examples on and warnings as errors.
- README's `run()`, with its pinning: 10 repetitions of at least 0.5 s after 0.2 s of
  warm-up, each run its own process. Each run was made once, so there is no A/B pair: a
  cell is a median, and a ratio between two cells comes from one process.
- The machine as above, on AC with the `balanced` profile and the `powersave` governor.
  The runs followed 53 minutes of the pbrt-v4 fork's timing renders on 20 threads. The
  package was at 45 °C before those renders and 56 °C after the bench; the bench's own
  temperatures and clocks were not recorded, and no check for other processes' CPU ran
  around it. The JSON's one-minute load averages, 2.0-15.0, trail the session's own work.
- Spread: the CV of single repetitions is 0.10-1.66% in the synthetic lookups and at
  most 0.97% (median 0.12%) on the dumps. In the one-thread builds it is at most 0.79%,
  but 5.86% for the 8192 Deposited build; on all threads it is 0.27-4.95%. A CV within
  one process does not show variation between processes, which reached 7.8% in M1's 1M
  lookups (Before v0.1).

The raw JSON is not kept in the repository.

### Synthetic iterations

README's synthetic iterations model 128^2 and 512^2 pixels. A query is one deposit's
point query over the visible points (`point/deposited`, the classic style) or one
visible point's ball query over the deposits (`ball/per_query`, photon storing). Found,
pops and visits are per query; pairs are over all queries, the same in both styles.

| Case | Visible points | Deposits | A query | Found | Pops | Visits | Pairs |
|---|---|---|---|---|---|---|---|
| `lookup/point/deposited` | 16384 | 40960 | 123.4 ns | 0.648 | 8.86 | 7.63 | 26.54K |
| `lookup/ball/per_query` | 16384 | 40960 | 254.2 ns | 1.62 | 26.3 | 14.2 | 26.54K |
| `lookup/point/deposited` | 262144 | 262144 | 366.8 ns | 10.3 | 20.1 | 27.6 | 2.692M |
| `lookup/ball/per_query` | 262144 | 262144 | 410.8 ns | 10.3 | 36.6 | 39.0 | 2.692M |

Builds in ms, of n visible points (Deposited) or n deposits (PerQuery). All threads are
CPUs 0-11, on the default backend or the pbrt-like pool; the speedup is the default's
over one thread:

| Policy | n | 1 thread | All threads | `pbrt_pool` | `pbrt_pool`/default | Speedup | Dispatches |
|---|---|---|---|---|---|---|---|
| `deposited` | 16384 | 1.533 | 0.4143 | 0.4786 | 1.155 | 3.7× | 5 |
| `deposited` | 32768 | 3.417 | 0.9982 | 0.9569 | 0.959 | 3.4× | 7 |
| `deposited` | 262144 | 32.89 | 5.976 | 6.381 | 1.068 | 5.5× | 24 |
| `per_query` | 16384 | 1.982 | 0.7557 | 0.7914 | 1.047 | 2.6× | 5 |
| `per_query` | 32768 | 4.070 | 1.269 | 1.261 | 0.994 | 3.2× | 7 |
| `per_query` | 262144 | 46.89 | 8.935 | 9.517 | 1.065 | 5.2× | 24 |

The task grain's one-thread builds, each on new deposits. From 1024 on, a build splits
until its subtrees hold 512 deposits and runs their n/512 tasks one after another, so a
task takes `bottom_ms` / (n/512); at 512 the build is one serial task. A task of 512
deposits takes 32-35 µs at either policy and every n:

| n | Deposited | A task | PerQuery | A task | Dispatches |
|---|---|---|---|---|---|
| 512 | 0.03431 ms | 32.01 µs | 0.03740 ms | 34.94 µs | 0 |
| 1024 | 0.07436 ms | 33.41 µs | 0.08443 ms | 35.45 µs | 1 |
| 2048 | 0.1639 ms | 34.43 µs | 0.1843 ms | 34.49 µs | 2 |
| 4096 | 0.3453 ms | 34.07 µs | 0.4015 ms | 34.32 µs | 3 |
| 8192 | 0.7499 ms | 34.67 µs | 0.8669 ms | 34.78 µs | 4 |

### Dumped iterations

The fork's profiling build dumped iterations 1, 32 and 64 of its `photons` lookup at
seed 0 (README): caustic-glass and cornell-glossy at 512^2, caustic-prism at 128^2, and
killeroo-gold-sppm at 256x192 (iteration 1 only). Every case is one thread.

The classic style (`visiblepoints`): a Deposited build of the visible points, then one
point query a deposit.

| Dump | Visible points | Deposits | Build | Point query | Found | Pairs |
|---|---|---|---|---|---|---|
| caustic-glass it1 | 252225 | 22799 | 29.53 ms | 923.9 ns | 32.4 | 738.9K |
| caustic-glass it32 | 252336 | 23002 | 30.02 ms | 546.1 ns | 8.12 | 186.8K |
| caustic-glass it64 | 252221 | 23089 | 30.12 ms | 509.1 ns | 6.50 | 150.1K |
| caustic-prism it1 | 10729 | 35369 | 1.100 ms | 125.4 ns | 2.18 | 77.08K |
| caustic-prism it32 | 10518 | 35282 | 1.069 ms | 118.9 ns | 0.943 | 33.28K |
| caustic-prism it64 | 10586 | 35272 | 1.096 ms | 102.7 ns | 0.767 | 27.07K |
| cornell-glossy it1 | 229318 | 175017 | 28.11 ms | 832.0 ns | 23.3 | 4.079M |
| cornell-glossy it32 | 229287 | 199645 | 28.67 ms | 485.9 ns | 5.40 | 1.079M |
| cornell-glossy it64 | 229316 | 191164 | 28.16 ms | 445.6 ns | 4.26 | 814.3K |
| killeroo-gold-sppm it1 | 43449 | 5474 | 5.017 ms | 232.4 ns | 0.632 | 3462 |

Photon storing (`photons`): a PerQuery build of the deposits, then one ball query a
visible point. Without the cull it stores every deposit; with it, those kept.

| Dump | Deposits | Kept | Build: all | Build: kept | Ball query: all | Ball query: kept | Found |
|---|---|---|---|---|---|---|---|
| caustic-glass it1 | 22799 | 13018 | 2.857 ms | 1.484 ms | 221.7 ns | 205.5 ns | 2.93 |
| caustic-glass it32 | 23002 | 12464 | 2.917 ms | 1.421 ms | 175.9 ns | 175.5 ns | 0.740 |
| caustic-glass it64 | 23089 | 12417 | 2.881 ms | 1.406 ms | 173.0 ns | 178.7 ns | 0.595 |
| caustic-prism it1 | 35369 | 13073 | 4.149 ms | 1.435 ms | 276.6 ns | 323.3 ns | 7.18 |
| caustic-prism it32 | 35282 | 13190 | 4.141 ms | 1.482 ms | 253.7 ns | 188.2 ns | 3.16 |
| caustic-prism it64 | 35272 | 13105 | 4.141 ms | 1.428 ms | 220.9 ns | 252.8 ns | 2.56 |
| cornell-glossy it1 | 175017 | 141503 | 28.66 ms | 21.59 ms | 581.4 ns | 558.5 ns | 17.8 |
| cornell-glossy it32 | 199645 | 160025 | 32.66 ms | 25.98 ms | 339.7 ns | 353.1 ns | 4.70 |
| cornell-glossy it64 | 191164 | 151838 | 34.31 ms | 23.79 ms | 309.2 ns | 307.5 ns | 3.55 |
| killeroo-gold-sppm it1 | 5474 | 1713 | 0.5872 ms | 0.1283 ms | 123.4 ns | 104.4 ns | 0.0797 |

- The kept deposits find the same pairs as all of them in every dump, so the cull lost
  none.
- On caustic-prism the kept map's ball query is slower than all deposits' at it1 and
  it64 and faster at it32. Its walk pops more ranges at it1 and it64 (33.6 against 24.0,
  and 27.7 against 21.4) and fewer at it32 (17.1 against 23.8).
- Each kept dataset also builds its copy of the visible points: those Deposited builds
  took 0.986-1.006 of the table's.
- These time the library alone, one query at a time on one thread, without pbrt's work
  per pair or its threads. The in-situ timings are in the fork's CAUSTICSKIT.md.
