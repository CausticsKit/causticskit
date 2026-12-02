# M1 microbenchmark baseline

The first measurement of the CPU runtime and core (PLAN.md 9 and 11), and the data for
Q17 (PLAN.md 12). Measured on 2026-12-02 at m1-bench d9e86c2: m1 at 1748eb7 plus the
microbench at 329b9a0.

- **Q17: the split layout is faster in every case measured.** On one thread a lookup
  takes 0.81-0.91 of the interleaved layout's time (geomean 0.87): 9-12% less at 100K
  photons, 13-15% less for a pick and 17-19% less for a gather at 1M. On twelve threads
  the split is also faster in every case, by 6-21%, but the spread is wider because the
  package ran at its 100 °C limit. The CPU condition for adopting the split ("no slower")
  is met; M3's GPU ABBA is still to come.
- **Library against mr-sanders.** A pick takes 0.87-0.91 of `photon_query`'s time. A
  timed Knn build takes 0.94-0.95 of the reference's time, and a Knn build 0.98 at 10K
  and 100K photons. **Regression: a Knn build of 1M photons takes 1.019 (caustic) and
  1.025 (uniform) of the reference's time, 29 and 40 ms more.** The likely cause is the
  serial payload permute that the split layout adds to the build, measured below at
  95 ms.

## Method

bench/README.md's protocol, run as written by one script (52 minutes, with nothing else
running).

- Build: gcc 16.2.1 with `-DCMAKE_BUILD_TYPE=Release -DOPENCAUSTICS_BUILD_BENCHMARKS=ON`:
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
  times added together (1.10 `benchmark_runner.cc`), so a twelve-thread Q17 repetition
  lasted only about 40 ms. Those runs were also repeated in ABBA order with
  `--benchmark_min_time=6s --benchmark_min_warmup_time=2.4`, giving 0.5 s of wall time
  per repetition (13 minutes). Both sets are reported.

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
| Thermal | One-thread runs: package 49-68 °C, CPU 4 at 3.6-3.8 GHz (mostly 3.8), never 5.0 GHz. This is probably the balanced profile's cap, since the package was far from its thermal limit. Twelve-thread runs: package up to 100 °C, its limit, with the P-cores at about 2.9-3.5 GHz |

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

The second is twelve threads: the split layout's lookups per second over all threads, and
the split/interleaved time ratio from the 40 ms protocol and from the 0.5 s one:

| Input | Density | Pick: split | Split/interleaved | With 0.5 s | Gather: split | Split/interleaved | With 0.5 s |
|---|---|---|---|---|---|---|---|
| caustic 100K | 8 | 8.34 M/s | 0.919 (0.878-0.974) | 0.831 (0.759-0.906) | 9.02 M/s | 0.905 (0.855-0.983) | 0.833 (0.764-0.903) |
| caustic 100K | 32 | 5.08 M/s | 0.907 (0.850-1.000) | 0.847 (0.784-0.903) | 5.39 M/s | 0.926 (0.832-0.979) | 0.860 (0.812-0.901) |
| caustic 100K | 128 | 2.39 M/s | 0.919 (0.890-0.981) | 0.904 (0.845-0.916) | 2.60 M/s | 0.919 (0.852-0.996) | 0.897 (0.860-0.916) |
| caustic 1M | 8 | 6.77 M/s | 0.835 (0.809-0.877) | 0.859 (0.854-0.861) | 7.38 M/s | 0.788 (0.770-0.815) | 0.831 (0.823-0.864) |
| caustic 1M | 32 | 4.14 M/s | 0.859 (0.814-0.884) | 0.888 (0.873-0.916) | 4.45 M/s | 0.831 (0.804-0.854) | 0.870 (0.838-0.901) |
| caustic 1M | 128 | 2.04 M/s | 0.883 (0.860-0.893) | 0.914 (0.900-0.930) | 2.22 M/s | 0.866 (0.822-0.878) | 0.893 (0.879-0.909) |
| uniform 100K | 8 | 9.31 M/s | 0.890 (0.827-0.946) | 0.911 (0.887-0.929) | 9.92 M/s | 0.860 (0.814-0.950) | 0.903 (0.887-0.918) |
| uniform 100K | 32 | 5.55 M/s | 0.884 (0.822-0.969) | 0.917 (0.894-0.931) | 5.84 M/s | 0.917 (0.853-0.961) | 0.913 (0.898-0.927) |
| uniform 100K | 128 | 2.66 M/s | 0.918 (0.872-0.995) | 0.941 (0.924-0.952) | 2.92 M/s | 0.919 (0.842-0.969) | 0.924 (0.909-0.936) |
| uniform 1M | 8 | 6.92 M/s | 0.832 (0.807-0.834) | 0.859 (0.850-0.871) | 7.40 M/s | 0.798 (0.777-0.804) | 0.820 (0.814-0.834) |
| uniform 1M | 32 | 4.18 M/s | 0.869 (0.860-0.878) | 0.888 (0.877-0.896) | 4.46 M/s | 0.848 (0.823-0.857) | 0.856 (0.845-0.860) |
| uniform 1M | 128 | 2.08 M/s | 0.865 (0.848-0.878) | 0.900 (0.890-0.907) | 2.26 M/s | 0.868 (0.838-0.878) | 0.878 (0.868-0.886) |

**Conclusion: the split layout is faster.** It wins all 24 one-thread cases and all 48
twelve-thread ones. None of their 288 pairs of single runs favours the interleaved
layout; the closest is 0.9998.

- One thread: split/interleaved has a geomean of 0.870 (range 0.811-0.914), with brackets
  under 2% wide.
  - At 100K photons the split saves 9-12% (pick geomean 0.905, gather 0.899). Both
    arrays fit in L3 there (2.3 MiB of nodes against 5.3 MiB of records), so the split
    wins by touching fewer cache lines a node.
  - At 1M it saves more (pick 0.858, gather 0.821). There the nodes (22.9 MiB) roughly
    fit the 24 MiB L3 and the 56 B records (53.4 MiB) do not.
- Twelve threads: the geomean is 0.875 (0.788-0.926) with 40 ms repetitions and 0.880
  (0.820-0.941) with 0.5 s ones. The package sat at 100 °C and its clock drifted: the
  medians of the second A run over the first span 1.02-1.13 and 0.95-1.18. A case can
  move by up to 0.09 between the two protocols, so these figures hold to about ±5%,
  against under 1% on one thread.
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
  within -1.4% to +5.4% of `photon_query` (from different runs, so not paired).
- **Timed Knn builds** take 0.94-0.95 of the reference's time.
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
    268 ms at 1M. mr-sanders' join, split and reach, timed in a scratch harness with the
    same pinning, take about 210 ms (21 + 185 + 3.5).
  - By difference, the radius search takes about 1332 ms in the library and 1361 ms in
    mr-sanders. The faster search over 24 B nodes saves roughly 30 ms at 1M, less than
    the permute costs. At 100K the permute is small and the library comes out ahead.
- The same serial permute probably also limits the twelve-thread Global and Deposited
  builds at 1M, which are only 2.0× faster than one thread against 2.5× at 100K (table
  below). Whether and how to shorten it is an open question for M6, and this baseline
  changes nothing. For example, an out-of-place gather would parallelize but needs a
  second payload array during the build.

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
