# CausticsKit 0.4: validation report (M4)

M4 added volume points (`csk::gather_ray`), `csk::KList<K>` (PLAN.md's `Gather<K>`), the
beams' 1D radius sequence, and `cskref` at tiers 3-5 with the consistency checks C2, C3 and
C5 and a fog scene (PLAN.md 11, M4 row). This report gives the milestone's statistical runs,
the smaller checks, the measurement of per-node boxes for `gather_ray`, each tier's line
count, and what departs from the plan.

- **Source.** m4-lib 8bb442f. Later M4 commits change only unit tests, CI and
  documentation. The merge of m3-lib up to c233ed8 adds GL9's device build, the CPU map
  clears and the GPU AUTO budget, which no check calls, and its gate reran every check at
  CI's size, so the results hold for m4-lib's tip.
- **Machine.** i7-13700H (20 threads), gcc 16.2.1, Release, warnings as errors, GPU off;
  GPU tests on an RTX 3090 (driver 615.78.08), CUDA 13.4.
- **Plan.** plan-m4, M4's executable plan, kept outside the repository; its decisions
  and deviations are in PLAN.md 18.
- **Runs.** 2026-12-05, 05:02-06:54 EST: 63 jobs of at most 15 minutes, all exit code 0.
  Times are under load (other builds shared the CPU); idle, each 16x check takes 23-37 s.

## Method (plan-m4 §7)

Each check compares estimators of one light-transport component on regions of the image.
- **Regions.** The image total, which is exact for any kernel radius because the sensor
  extends past the signal; 8×8 bins of 16 px (4×4 per depth window for the fog); C2's
  shadow; strips along v for C5; the fog's near and far depth windows, which are exact.
  Regions under 10⁻³ of the pooled total are not judged [Bourgon et al. 2010].
- **Tests.** Welch's t with Welch-Satterthwaite degrees of freedom over 32 seeds an
  estimator; a paired t where two estimators share photons (fog points against beams).
  A check fails if any region's p is below 0.01/K, K its regions (Bonferroni, family α
  0.01). A ± below is the 95% half-width, 1.96 SE.
- **Calibration.** An A/A run, one estimator against itself on disjoint seed sets, must
  give uniform p-values (Kolmogorov p > 0.01) and no more red pairs than α allows, before
  any gate is trusted. Plan-m4 §7 allowed no red pair (§8).
- **Power.** At the milestone size, 16 times CI's samples, the standard error of every
  relative total is at most 0.25%, so a 1% bias fails at t ≈ 4. CI runs at 1x and catches
  gross errors.
- Fixed seeds: every CI outcome is deterministic. A red is investigated, never reseeded.

## 1. The checks at 16x

Every check passes, with SE at most 0.22% (S1's caustic NEE/BSDF pair).

| check | command | comparison | total ratio ± 95% | SE | smallest p (regions) | level | wall |
|---|---|---|---|---|---|---|---|
| S1 direct | `cskref s1 16` | NEE / BSDF | 0.9998 ± 0.0008 | 0.04% | 4.57e-4 (65) | 5.13e-5 | 22.9 s |
| | | MIS / NEE | 1.0001 ± 0.0001 | 0.005% | 0.0369 (65) | | |
| | | MIS / BSDF | 0.9999 ± 0.0008 | 0.04% | 3.86e-4 (65) | | |
| S1 caustic | | NEE / BSDF | 0.9987 ± 0.0044 | 0.22% | 0.0129 (23) | 1.45e-4 | |
| | | MIS / NEE | 0.9998 ± 0.0034 | 0.17% | 0.0215 (23) | | |
| | | MIS / BSDF | 0.9985 ± 0.0042 | 0.21% | 0.0574 (23) | | |
| S1 photons | | caustic photons / MIS | 1.0028 ± 0.0028 | 0.14% | 0.0254 (23) | 1.47e-4 | |
| | | sphere photons / PT | 0.9997 ± 0.0021 | 0.11% | 0.0118 (45) | | |
| C3 | `cskref c3 16` | hybrid / PT | 1.0000 ± 0.0028 | 0.14% | 0.174 (9) | 1.11e-3 | 24.1 s |
| C2 | `cskref c2 16` | hybrid with the sphere / PT without | 1.0000 ± 0.0003 | 0.015% | 0.0043 (46) | 2.17e-4 | 50.3 s |
| | | the shadow region | 0.9995 ± 0.0008 | 0.04% | | | |
| C5 | `cskref motion 16` | hybrid, moving / PT, moving | 1.0002 ± 0.0028 | 0.14% | 0.081 (5) | 2.0e-3 | 35.9 s |
| | | hybrid, moving / C3's PT, still | 1.0006 ± 0.0028 | 0.14% | 0.223 (5) | 2.0e-3 | |
| fog | `cskref fog 16` | points / PT, channels 0, 1, 2 | 0.9985, 0.9987, 0.9984 ± 0.0021-0.0022 | 0.11% | 0.0361 (105) | 3.17e-5 | 47.8 s |
| | | beams / PT | 0.9992, 0.9991, 0.9992 ± 0.0012-0.0014 | 0.07% | 0.0306 (105) | | |
| | | points / beams, paired | 0.9994, 0.9995, 0.9993 ± 0.0016 | 0.08% | 0.0287 (105) | | |
| fog, first collisions | `cskref fog --collision 16` | points / PT | 0.9996 ± 0.0019-0.0020, each channel | 0.10% | 0.0159 (105) | 4.76e-5 | 43.2 s |
| | | points / beams, paired | 1.0005 ± 0.0014, each channel | 0.07% | 0.018 (105) | | |

The level is 0.01 over the check's regions; S1's and the fog's families each span the
comparisons listed under them.

**MIS shares.** Photons carry 0.643 of the hybrid's caustic in C3 and C5, and 0.689 in
C2's shadow; each side must carry 20-80% for "hybrid = PT" to test the weights.

## 2. A/A calibration at 16x

20 pairs of disjoint 32-seed sets an estimator. A pair is red if its Bonferroni family
fails. The estimator passes if Kolmogorov's p over all its p-values exceeds 0.01 and
P(Binomial(20, 0.01) ≥ red) > 0.01.

| check | estimator | p-values | red pairs | Kolmogorov p |
|---|---|---|---|---|
| S1 | direct: NEE, BSDF, MIS | 1300 each | 0 | 0.924, 0.419, 0.94 |
| S1 | caustic: NEE, BSDF, MIS, photons | 460 each | 0 | 0.865, 0.497, 0.57, 0.33 |
| S1 | sphere: PT, photons | 900 each | 0 | 0.986, 0.202 |
| C3 | hybrid; path tracing | 180 each | 0 | 0.937; 0.962 |
| C2 | hybrid | 920 | 0 | 0.183 |
| C2 | path tracing without the sphere | 920 | 0 | 0.924 |
| C2 | path tracing of the caustic | 360 | 2 | 0.0627 |
| C5 | hybrid | 100 | 1 | 0.349 |
| C5 | path tracing | 100 | 0 | 0.993 |
| fog | path tracing; points; beams | 700 each | 0; 0; 1 | 0.605; 0.217; 0.177 |
| fog, first collisions | points | 700 | 0 | 0.455 |

All 20 estimators pass: 400 pairs, four red. One red pair has probability 0.18 under a
calibrated test. Two (C2's path tracing of the caustic) have 0.017, so that estimator was
rerun over 100 pairs, the 20 included: 3 red (P(Binomial(100, 0.01) ≥ 3) = 0.079),
Kolmogorov p 0.588 over 1,800 p-values. Its reds lie in bins of 0.23-0.80% of the total;
Kolmogorov p is 0.238 over the bins under 1% of the total and 0.876 over the rest. It is
calibrated, and the 20-pair result was its tail. It enters C2 only as an edge check.

Earlier calibrations, all passed: 1x (100 pairs) and 4x (20 pairs) for S1, C3, C2 and C5;
1x (100 pairs) for the fog, channel 0. Not run, as duplicates: motion's "C3, path
tracing" (c3's estimator and seeds), and `fog --collision`'s path tracing and beams (the
recipe changes the points only).

## 3. Kernel bias in the bins: r against r/2

Kernel mass that crosses a bin's border biases the bin. Plan-m4 §7 bounds it at about 10⁻³
relative and checks it once: the hybrid at radius r and r/2, whose bin differences must be
within noise. At 16x the pixel clip does not bind (the knn radius averages 0.2 px against
16 px bins), so the check halves the knn radius itself, in a scratch build. r/2 is paired
with r rebuilt the same way, on the same seeds, photons and camera samples (31 df), and
each difference is compared with the gate's own SE in that region.

| estimator | total, r/2 over r | regions below 0.01/K | largest difference | largest \|r/2 − r\| / gate SE | r/2 against PT |
|---|---|---|---|---|---|
| C3 hybrid | 1.00005 ± 0.00039 | 1 of 9: +0.20% ± 0.11% (0.41% of the total) | −0.49% ± 0.30% (p 0.0032; 0.13% of the total) | 0.20 | 1.0001 ± 0.0028, pass |
| C2 hybrid | 1.00003 ± 0.00002 | 8 of 46: −0.0014% to −0.0034% | the shadow, +0.022% ± 0.015% | 0.21 | 1.0000 ± 0.0003, pass |
| S1 caustic photons | 0.99887 ± 0.00337 | 0 of 23 | +1.3% ± 1.3% | 2.3 (noise) | 1.0016 ± 0.0042, pass |
| S1 sphere photons | 1.00043 ± 0.00160 | 0 of 45 | −1.3% ± 0.9% | 2.5 (noise) | 1.0001 ± 0.0029, pass |

**Within the gate's noise.** Every hybrid bin's difference is at most 0.21 of the gate's
SE there, and the r/2 runs pass as r does. The paired test is far stronger than the gate
and resolves the kernel's second-order bias: in C3's four bright bins (21-29% of the
total each) at most 0.054%, but up to −0.49% ± 0.30% in a bin holding 0.13% of the total,
where a kernel's relative bias is largest. Plan-m4 §7's 10⁻³ holds for the totals and bright
bins, not for such low-signal bins. S1's photon images look up one point a pixel, so
halving r raises their variance (± 0.0028 to 0.0042), and their differences are noise.

Not run: C5 (its timed maps keep r: rescaling would re-deposit times whose h a build
sets) and the fog (plan-m4 §7's check is the hybrid's; the fog's bins are blurred by at most
its half-pixel clip).

## 4. C5's time widths and the sensor's edge

| run | v·h mean | v·h largest |
|---|---|---|
| CI (`cskref motion`) | 2.17 px | 16.91 px |
| 16x | 1.56 px | 36.37 px |

v·h is how far a deposit's time kernel reaches along v, |v| = 10. It exceeds 0.5 px, so
C5 gates strips along v and the total, not 2D bins (plan-m4 §6.4).

The exact regions need each kernel's mass on the sensor, so the largest mean of 32 pixels
along the sensor's border over the peak pixel must be ≤ 10⁻⁴. The largest is 4.8×10⁻⁵
(C3's path tracing at CI); C5's is 4.6×10⁻⁵, S1's caustic 3.1×10⁻⁶, C2's caustic and S1's
sphere 0.

## 5. The smaller checks

In the local gate (CI runs the consistency label in linux-gcc alone, PLAN.md 18), at CI's
size: gcc and clang Release; the sanitizer builds run the seeded checks (`c1`'s three and
`sppm`) at 4 seeds, and the fog in smoke mode under ASan, not under TSan (§9).

| check | test | gate | result |
|---|---|---|---|
| C1, tier 2's convergence | `cskref_c1` | RMSE slope −1/3 ± 0.05; α = 1 plateau at the kernel's bias, 1 ± 0.1 | −0.348, 1.008 |
| C1 under a Pairs guide | `cskref_c1_pairs` | the same | −0.354, 1.003; RMSE after 256 passes 0.00801 against Power's 0.01119 |
| C1 through `KList<3>` | `cskref_c1_klist` | the gather's slope −1/3 ± 0.05, the list's excess MSE −1/2 ± 0.05 | −0.353, −0.511 |
| Jensen's caustic map | `cskref_tier1_knn` | RMSE ≤ 1.5 × 0.1346, a Gamma(k, 1) model at k = 60 | 0.1393 |
| guided emission learns | `cskref_tier3` | the last pass stores over twice the first's photons | 17,378, then 51,672 at 8 passes (55,975 at 64) |
| SPPM, both styles | `cskref_sppm` | styles within 1e-5; mean relative error within 4 SE plus the kernel-bias bound | differ by 0; −0.00029, SE 0.00105, bound 0.00196 |
| the fog, progressive | `cskref_fog_progressive` | RMSE slopes −1/3 ± 0.05 | points −0.353, beams −0.353 |

The fog's slopes over six disjoint 16-seed sets: points −0.355 to −0.340, beams −0.365 to
−0.331, against −0.350 expected from PPB11 eqs. 13 and 15 over 4-256 passes.

Unit tests M4 added: `PhotonMap.RayGatherIsBruteForce`, `RayGatherIsUnbiased`,
`RayGather.TilingSegmentsCountAPhotonOnce`, `KeepsWhatTheGrownBoxRoundsOff`,
`Slab.ZerosNansAndGrazes`, `Records.HgMediumVolumePoint`; `KList.ReplaysTheGatherUpToK`,
`IsUnbiasedAndUniform`, `PcgIsJarzynskiAndOlanos`, and on the 3090
`OptixLink.KListReplaysTheGatherUpTo3AndIsUnbiased`; `PhotonMap.StaticTimedIsUntimed`,
`Beams.StaticTimedIsUntimed`; `Radius.GlobalMatchesKz11AndPpb11` (dims 1).

**Gate-lib on 8bb442f** (M3's GL10 merged): gcc and clang 170/170, ASan 166/166, TSan
140/140, nvcc and clang CUDA compile (the OptiX programs' PTX unchanged), and on the 3090
266/266 with 97/97 GPU tests, no Xid. The later test and CI commits reran gcc, clang,
ASan and the GPU lanes.

## 6. `gather_ray` against per-node boxes

PLAN.md 5 asks M4 to measure Jar08 Alg. 1's per-node boxes against the library's walk,
which grows each kd range's implicit box by its scalar reach and clips it to the query's
radius (`bench/gather_ray.cpp`, arm A the library, arm B the boxes). Before timing, both
arms must find the same (i, t, w) bits on every ray. Fog: `cskref fog --dump`'s 7,688
volume points, Knn(32); shaft: 2²⁰ photons, a dense Gaussian shaft in a uniform cube.
`straight` rays are an orthographic camera's at half a pixel's radius, `cone` a pinhole's,
`unclipped` the straight rays at the photons' own radii (Jar08's estimate).

Per ray (the same under gcc, clang and ASan):

| map / rays | found | A visits | B visits | B/A visits |
|---|---|---|---|---|
| fog / straight | 0.365 | 60.9 | 336.8 | 5.53 |
| fog / cone | 0.424 | 71.7 | 344.7 | 4.81 |
| fog / unclipped | 131.3 | 436.6 | 336.8 | 0.77 |
| shaft / straight | 50.3 | 951.5 | 3248.6 | 3.41 |
| shaft / cone | 55.9 | 807.4 | 2226.0 | 2.76 |
| shaft / unclipped | 1207.1 | 4114.0 | 3248.6 | 0.79 |

Time a ray on one 5.0 GHz P-core, ABBA over 16 pairs after an A/A of 8 (bench/README.md),
ratio of medians with a 95% bootstrap interval:

| fog / rays | A/A | B/A | A | B |
|---|---|---|---|---|
| straight | 1.000 [1.000, 1.000] | 2.749 [2.749, 2.750] | 692 ns | 1903 ns |
| cone | 1.000 [1.000, 1.000] | 2.284 [2.283, 2.284] | 934 ns | 2134 ns |
| unclipped | 1.000 [0.998, 1.000] | 0.784 [0.783, 0.784] | 5849 ns | 4584 ns |

The shaft, one run of 10 repetitions, not ABBA: B/A 1.91 straight, 1.56 cone, 0.82
unclipped. Arm B reads its boxes from a sparse 25.2 MB array, past the 24 MB L3, so its
shaft times may be high from the layout alone (the fog's 184.5 kB fits in L2). Stored
compactly, they would take 24 B a range, about 6 B a node at 8 photons a leaf.

**Not adopted.** The boxes hold the photons' own balls, which no query radius narrows, so
under a camera's clip they test 2.8-5.5 times the nodes and run 2.3-2.7 times slower on
the fog (1.6-1.9 on the shaft, one run). They win only at the photons' own radii (0.78).
Per-node boxes stay an M6 candidate (PLAN.md Q25), to be measured there with the query's
clip applied to them.

## 7. What each tier asks of a host

PLAN.md 4.6's test: a tier's host code is a few obvious calls, and no tier needs a custom
record, functor or allocator. Counted over `cskref`'s sources (a tier counts what it adds to
the tier below). *Calls* are library call sites; *library lines* hold a call, a library
type or value, or read a library result; *host lines* are every code line of the span,
mostly the host's own walk and path tracer, which a renderer already has.

| tier | what | mode | calls | library lines | host lines |
|---|---|---|---|---|---|
| 1 | device, Power guide, pass blocks, `build(knn)`, `gather` | tier1 | 27 | 26 | 78 |
| 1 | Jensen's k nearest (`per_query`, `gather_knn`) | tier1 knn | 11 | 9 | 30 |
| 1 | S1's area-light photon walk | s1, c3, c2, motion, fog | 14 | 12 | 64 |
| 2 | the pass loop with `Radius::global` | tier2 | 7 | 9 | 35 |
| 2 | SPPM, both styles | sppm | 28 | 26 | 63 |
| 2 | `KList<3>` in place of the gather | c1 klist | 4 | 4 | 4 |
| 3 | Pairs guide, `aim`, `credit`, `update`, `feedback` | tier3 | 14 | 16 | 40 |
| 4 | `pick` with `FluxLuminance`, the `mis` chain and weights | c3, c2 | 14 | 15 | 75 |
| 5 | beams, `gather_ray` with `HgMedium`, `FixedSum` | fog | 24 | 25 | 74 |
| 5 | motion: three arguments, no line | motion | 0 | 0 | 0 |
| 5 | GPU pick and gather programs (`tests/gpu`) | klist.cu, link_*.cu | 11 | 11 | 25 |
| 5 | GPU beam gather (raygen and intersection) | beam.cu | 7 | 6 | 22 |

- The hybrid needs 27 library lines in all (the photon side's 12 and tier 4's 15),
  against plan-m4 risk 7's alarm at about 40.
- Motion adds three arguments: the pass's `timed` flag, the deposit's `PhotonTime`, and
  the camera time in the pick's `Query`.
- Every CPU tier uses the library's records (`RgbPhoton`, `RgbBeam`), functors
  (`FluxLuminance`, `HgMedium`) and allocation; `gather`'s visitor is a lambda.

Three cases for the user's judgement, none changed in M4:
1. **The GPU gather's visitor must be a named type.** `csk::optix::gather_anyhit<V>()`
   instantiates it in the any-hit program, where a lambda cannot reach, and the library
   ships `KList<K>` but no visitor for a deterministic full sum. A host writes one, as the
   tests' 6-line `LinkVisit` (`tests/gpu/kd_walk.h`). A candidate API finding under
   PLAN.md 4.6's "functor": a library `FixedSum` or flux visitor would close it.
2. SPPM's classic style deposits pixel indices, `csk::PhotonPass<uint32_t>`, by design (the
   pbrt-v4 fork's style); photon storing needs no such record.
3. The GPU beam raygen packs a `FixedSum<3>` into six payload words by hand, as
   mr-sanders does; only the intersection side has helpers. An M3 API note.

## 8. Departures from the plan

| item | departure |
|---|---|
| GM2 `gather_ray` | the box's outward step is \|x\|·2⁻²³, not `nextafter`, which doubled the walk's cost; a 2⁻²¹ rounding margin (Higham's γ₅) that no test can isolate |
| GM3 `KList` | Lemire's multiply-shift for the slot instead of a clamped float u·n; Šidák over 150 checks; a χ² with Rao and Scott's finite-population correction |
| GM4 | beams are tested too (`Beams.StaticTimedIsUntimed`) |
| GM5 S1 | regions judged only at ≥ 10⁻³ of the pooled total; an A/A passes on Kolmogorov p > 0.01 and red pairs within Binomial(pairs, 0.01) at 0.01, not plan-m4 §7's "no family red", which a calibrated test fails 18% of the time at 20 pairs; at 16x, the fog's beams, C5's hybrid and C2's caustic path tracing had 1, 1 and 2 red pairs |
| GM6 C3, C2 | C3's light faces the caster; C3's caustic feature is about 6×10 px, not ≥ 16; the pixel clip binds at CI only; the MIS share is gated over the sensor (C2: the shadow); C2's reference is NEE alone |
| GM7 C5 | strips and the total only, since 2D bins fail at 16x from the time blur; v = 10 |
| GM8 tier 3 | no `ck20_prior`: S0 has one pair, whose prior normalises to 1 (`docs/tier3-guided.md` shows the priors); `c1 pairs` runs C1's whole gate and takes 36.6 s, over plan-m4 risk 4's 30 s per test (the consistency label, about 77 s, is within its §9's 5 min) |
| GM9 SPPM | the bias bound at r0², not the final r²; the styles are also compared at C1's points |
| GM10 flavours | `c1 klist` gates two slopes, the gather's and the list's excess, since n per query stayed at 34-194 instead of falling toward K; `tier1 knn`'s RMSE is gated |
| GM11 fog | 4×4 bins per depth window; the path tracer reaches the light by NEE only |
| GM12 boxes | an `unclipped` ray set; about 300 code lines against 150; no ABBA on the shaft (M6) |
| GM13 dims 1 | extends the Radius test; the band −1/3 ± 0.05 while the fit expects −0.350 |
| plan-m4 §6.8, tier pages | tier 5's GPU part takes `tests/gpu` as its example, not `cskref` (CPU only, PLAN.md 9) |

Line counts against plan-m4 §10, from m3-lib's 3f3a43f:
- the library +206/−16 (plan: about 136);
- tests +801/−164 in M4's own commits;
- `cskref` 2,854 lines, from 407 (plan: about 1,350; risk 7: about 1,600): 2,546 of host
  code, 242 of unit tests and 66 of CMake. Most is scene and path-tracer code a renderer
  already has (§7);
- the bench +375 (plan: about 150);
- the docs: `conventions.md` +51/−2 (plan: about 50), the four tier pages 415 lines (plan:
  about 150), and this report 312 lines (not estimated).

## 9. Notes

- PPB11 App. B, eq. 31 to 32, writes r where r² seems due.
- C5 cannot see a wrong time width: 4x widths pass at 16x. Unit tests cover the widths:
  `TimeKernel.IntegratesToOneOnTheShutter`, `PhotonMapParity.MatchesMrSanders`,
  `Beams.TimeWidthsMatchMrSandersOnAnyThreads`.
- The fog's A/A judges channel 0's 35 regions, while its gate judges all three channels'
  105. The paired points/beams test has no A/A: it would be identically 0.
- At CI, the fog's path tracing on seeds 1-32 is 0.64% low against beams (3.1σ); other
  seed sets agree, so it is chance.
- The fog's progressive slopes do not test bias convergence: the fog's kernel bias is
  negligible. Their band leaves the beams' edge 2.7 sd away, and a mutant giving the points
  dims 3 fails by only 0.018; revisit it if the scene, passes or seeds change.
- `csk::FixedSum` truncates every term, −0.5 in its last place per add. Beams ran −0.15%
  low at 64 times CI's photons (`cskref fog 64`) until `fog.cpp` scaled its terms by n.
  Changing it is a library and mr-sanders bitwise decision (M5).
- The fog tests run only with beams on: TSan never runs them, and ASan runs them in smoke
  mode (§5).

## 10. What did not run

- CI has run M4's commits on Linux and CUDA, and on every platform at m6-lib's tip, which
  holds them; a final all-platforms run comes before the tag.
- The shaft's ABBA (§6): its setup takes 11 s a process, so 50 runs did not fit a 15-minute
  timing session. It moves to M6 with arm B.
- The r/2 check on C5 and the fog (§3).
- The version was still 0.2.0 when these ran; 0.4.0 followed 0.3.0 (PLAN.md Q29) and changed no code.
