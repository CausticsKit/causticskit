# M2: mr-sanders on CausticsKit (report)

Written when the library was named OpenCaustics, with the prefix `oc`: the mr-sanders commits below, and the library commits they pin, carry those names. This text uses the new ones.

2026-12-04. Local, i7-13700H and RTX 4070 Laptop; the multi-GPU gate also used an RTX 3090 eGPU.
Plan: PLAN.md §10 and §11, and the M2 work plan and its critic
(`~/Documents/oc-work/plan/plan.md`, `critic.md`; every critic gap accepted).

## Summary

mr-sanders (MRS) now builds its CPU photon map, its caustic guide, its beam BVH and their CPU
lookups with CausticsKit, pinned by full SHA. MRS's host-only copies of that code are deleted.
Code that a `.cu` file compiles stays in MRS until M3, which moves the device side onto
`csk::optix`, `csk::beam` and `csk::gpu` (PLAN §10.1).

- **Results.** CPU and single-GPU renders are main's bit for bit at every commit (the GPU from W2 on;
  W1 changes no source). xpu, which is not deterministic at main either, matches main statistically.
- **Memory.** Peak RSS is 10-18% below main's on every configuration measured.
- **Speed.** ABBAs on the CPU, the GPU and xpu put M2 within the pre-registered tolerance of
  main's time on every scene. The largest point estimate above main's is _misc_caustic on the GPU,
  3%, slower in all four pairs; the others above 1.00 are within 2% (open item 2). The GPU and xpu sets ran after a reboot (12-04 evening).
- **Multi-GPU.** Bitwise at the final code: a render on the 4070 and the 3090 equals one GPU's,
  and M2's equals main's.
- **Not run:** the 168-file AOV gate: its scene is not on this machine.

| | |
|---|---|
| mr-sanders branch | `opencaustics-m2`, tip 1bbaf72 (tree bfc1a66), six commits on main 5dd3702. Local only, never pushed |
| Library pin | m2-lib c1f851bba7b6a927d62ff01406cb876769c2dce6 (pushed): main's 0.2 merged, plus M2's library changes |
| Base | `build-base`, MRS 5dd3702, Release without LTO. Its CPU outputs equal 230e2ac's, so the cached `base-out` stands |
| Candidate | `build-m2`, tree bfc1a66, Release without LTO, built from a clean checkout of the pin (`pin.sh`) |

## The mr-sanders commits

Each commit's message gives what it changed, why, and what was verified, with numbers. Before the
rebase onto 5dd3702 the branch ran on 230e2ac. Results measured only there are labelled so in the
messages; W7 repeated the ASan, LTO, fetch and dev-preset checks, and the CPU timing, on the final
code.

| Commit | Item | Files | Review rounds |
|---|---|---|---|
| ee84606 | W1: pin and link | CMake, CMakePresets.json, README | six |
| 4c4aa3f | W2: the guide | `caustic_guiding.*`, `caustic_tagging.cpp`, `render_engine.*`, CMake | six |
| a44daf1 | W3: the photon map | tracer, engine, `caustic_maps.h` (new), `ray_state.h`, `path_pool.cpp` | six |
| 458777a | W4: the CPU lookup | `integrator.cpp`, `caustic_maps.h`, `photon_tree.h`; `photon_map.*` deleted | six |
| 7779464 | W5: beams | tracer, `volume_integrator.cpp`, engine, `path_pool.cpp`; `photon_beams.*` deleted | six |
| 1bbaf72 | W6: final pin, build stats | `Dependencies.cmake`, `caustic_maps.h`, `render_engine.cpp` | four |

The counts include the branch review and the check of its fixes.

**W1, ee84606.** `cmake/Dependencies.cmake` fetches CausticsKit by full SHA after MRS's own
Embree and TBB, so the library's runtime links those targets and its beam map compiles against
MRS's static Embree 4.4.1 at instance level 4, not the system's shared one at level 1: MRS hands the
library its own RTCDevice, and Embree's context structs differ between the two. The library's
targets are SYSTEM, static and hidden, so `src/api`'s `--exclude-libs` keeps them from a host DCC;
`sanders` links them PRIVATE. The CMake floor rises to the library's 3.25. Nothing calls the
library yet.

**W2, 4c4aa3f.** The guide's table, visibility feedback and learning move onto `csk::Guide`.
`CausticGuiding` keeps the tags, the priors (now through `sphere_solid_angle` and `ck20_prior`,
floored at 1e-8 so the guide keeps every pair) and the device's `CausticPair` array, copied from the
guide's own pairs. `update(k)`, `reset()` and every credit (`guide::credit` at pair * 256 + cell) are
the guide's, and the device's `unsigned long long` table goes to `add_feedback` uncopied (library
L4; the pin moves 9ac2175 to 35dbb20 for it). The engine creates the device once, only when
caustics are on, with the AUTO budget, errors as warnings and `-j` threads; `sanders` now links the
library PUBLIC, since `render_engine.h` holds the guide. A caster with empty bounds is no longer
tagged (see "Intended differences").

**W3, a44daf1.** The library builds the surface photon map. The CPU tracer pushes each 4096-path
block into the pass's block of that index, a GPU each wave's compacted photons from one reused
buffer, and the library joins them in index order, so the map is the same under any schedule. A
photon is the library's node, refracted, chain and backfacing in its host bits, plus a
`csk::RgbPhoton`: 56 B, as `SurfacePhoton` was. A pass is clamped to what the budget allows (one
warning), the build is `Radius::knn(16, scene radius)`, and a failed build leaves the map empty.
`CausticViews` holds the views and generations; `IntegratorCtx` only forward-declares it, so the ISA
kernels see no library header. `restart()` builds the map from an empty pass, as main's 69208fd
does. Until M3 the GPU upload interleaves the map back into `SurfacePhoton`, 65536 at a time.

**W4, 458777a.** The camera path's photon lookup is `csk::pick` over the view, with the same
arithmetic in the same order. `pick_photon` fills the `PhotonQuery` that `caustic_estimate` reads;
the lookup credits by `guide::credit` and weighs against path tracing by
`mis::photon_weight(pb, pl, 16)`. `photon_map.{h,cpp}`, `walk_photons`, `photon_query`,
`kPhotonLeaf`, `record_visibility` and W3's interim CPU interleave go. `photon_tree.h` keeps what the
device reads and its `reservoir.h` include, without which the device gate's PTX numbers its
constants in another order; shade.cu's comments still name `photon_query`.

**W5, 7779464.** Volume caustics gather from `csk::BeamMap`, built on MRS's RTCDevice, COMPACT under
`compact_bvh` and at HIGH quality. A beam is the library's 32 B header, refracted in its host bits
(library L3), plus a `csk::RgbBeam`: 64 B, as `PhotonBeam` was. `HostMarch::gather_beams` hands
`beam_query`'s window to the map's gather, and its functor adds the rest of `beam_estimate` in its
order (scattering, HG phase, the two legs over the cull's survival, `mis::photon_weight`, the time
kernel, a `FixedSum<3>` with the refracted split) and credits through `guide::credit`. `restart()`
builds the beams empty too, and `upload_beams` interleaves back into `PhotonBeam` until M3.
`photon_beams.{h,cpp}`, `record_visibility_beam`, `cell_id_` and `BeamLight` go.

**W6, 1bbaf72.** The pin moves to c1f851b: main's 0.2 merged in (faster photon builds and walks;
Knn keeps MRS's serial splits, and so its bits), plus the chunked pass storage. The lookup and the
interim device copy read the flags through `PhotonMapView::host_bits(i)`; a beam view has no such
accessor. `run_passes` is not used: a Knn run is one build anyway, the photons are sized to the
budget before tracing, and every worker reads the map through the render pass, not in a callback.
The `-v 3` "caustics pass" line adds what the pass's library builds took, the photon map in ms with
its seven phases and the beam map, as differences of `cskDeviceGetStat`'s sums, so they add up over
a run and carry nothing over a restart; the guide's build gets its own line. The message records
the chunk fix's system-time cost (see "Memory").

## Gates

Logs are under `~/Documents/oc-work/out/`, listed under "Evidence". "Bitwise" means
`cmp.py ... identical N/N`, with the count asserted.

### Every commit

| Gate | Commits | Result |
|---|---|---|
| G-C: build without new warnings, `pin:` line logged | W1-W6 | pass |
| G-C: t0 against 5dd3702 | W1-W6 | 22/22 |
| G-C: CPU bit identity (29 renders and their AOVs) | W1-W6 | 58/58 |
| G-C: CPU caustic extras, 16 spp (2 photon passes, timed maps, beams) | W1-W6 | 8/8 |
| G-C: device modules | W1-W3 | byte-identical to 5dd3702's |
| G-C: device modules | W4-W6 | PTX without `.loc`/`.file` and the bitcode identical; the 6 OptiX-IR modules built without `-lineinfo` identical |
| G-G: GPU bit identity and extras | W2-W6 | 58/58 and 8/8 |
| G-G: registers (`regs.py`, 13 functions, unguided and guided) | W2-W6 | equal to 5dd3702's |
| G-G: 53 demo hashes | W3-W6 | unchanged |
| G-G: xpu smoke (water-caustic, caustic-beam-test, 192x108 16 spp) | W2-W6 | 2/2 with no `bad=`, `fallback=` or WARN |
| Independent review | W1-W6 | see the commits table |

Notes:
- W1 was gated against its own pin, 9ac2175. W1 changes no C++ or CUDA source, so G-G did not run
  on it.
- After the rebase, G-C ran on every commit, and G-G on W2-W6.
- W6's G-G ran on a tree that differs from the final one by one reworded comment. The final
  `sanders-render` and `libsanders.so` are byte-identical to the gated build. W7's GPU gates (below)
  ran on the final binary itself.

Register figures (registers / stack B / spills B):

| Program | Unguided | Guided |
|---|---|---|
| shade | 218 / 8520 / 0 | 255 / 8072 / 4 |
| march | 255 / 32792 / 300 | 255 / 33016 / 312 |

### Final code (PLAN §10.3 and the plan's G-FINAL)

| # | Gate | Result | Verdict |
|---|---|---|---|
| 1 | GPU caustic list. Seven scenes at 192x108, 8 and 16 spp; classroom 480x270 16 spp; surface caustics on; seed 5 | identical 15/15 | pass |
| 2 | 168 caustic AOV files (`aov_arms.sh`) | not run: `wc/water_caustic_aov.sand` (sha256 54aafa6e…) is not on this machine, and none of the 6159 `.sand` files under ~ has that hash; there is no base set either | **not run** |
| 3 | 53 GPU demo hashes | `diff` against the base is empty. `demo_hash.sh` exits 1 on both arms for main's own two scenes (below) | hashes unchanged; "exits 0" not met by either arm |
| 4 | t1 (`verify.py t1` against the manifest re-recorded on the base) | 5/5 in band. Every MAE equals the base's to 10 digits: pav 7.583169e-3, manylight 5.230606e-1, hair 1.457854e-3, vdb 3.067171e-3, caustic 1.504628e-1 | pass |
| 5 | xpu, paired-seed means (8 seeds, 320x214 64 spp; pass if \|ratio − 1\| ≤ 2 SE) | water-caustic 1.00001 ± 0.00002 (z +0.43); caustic-beam-test 1.00001 ± 0.00001 (z +1.07) | pass |
| 5b | xpu relMSE (critic; paired SE; reference: one 4096-spp base GPU render per scene, seed 900) | water-caustic 0.99837 ± 0.00121 (z −1.35); caustic-beam-test 1.00042 ± 0.00042 (z +0.99) | pass |
| 6 | Multi-GPU at the final code (4070 + 3090 eGPU, `options.gpus 0,1`; water-caustic 640², _misc_caustic 1280x720, 64 spp, 8 paired seeds) | M2 vs main on both GPUs: identical 8/8 and 8/8. M2 on both vs M2 on the 3090: 8/8 and 8/8 (and 2/2 each with the 3090 listed first). Each card alone (192x108 and 480x270, 16 spp, seed 5) renders M2 and main alike, and the cards render alike (4/4 each). No Xid; no warning in sets b and c (set a's one is main's own OptiX cold-cache warning) | pass, bitwise |
| 7 | Peak RSS ≤ +1% (wait4's `ru_maxrss`, OIDN on the CPU, paired with main) | M2/main 0.825, 0.840, 0.898, 0.836 (table under "Memory") | pass; classroom passes on the mean only |
| 8 | ABBA timing | CPU, GPU and xpu: every scene and sum passes (under "Speed") | pass |
| 9 | Independent review of the branch | BR-1 to BR-8, fixed in the messages (BR-2, 3, 4, 7) and in this report (BR-1, 5, 6, 8), and the fixes checked | done |

Gate 1's scenes are water-caustic, `_misc_caustic`, caustic-beam-test, volumetric-caustic,
teapot-full, test_dispersion and test_transp_split.

Gate 3's two scenes: `demo_hair_shadow_minwidth` falls back to the CPU and `demo_noise_normal`
fails to load. Both do the same at main.

### The critic's additions

| Gate | Result |
|---|---|
| GPU base deterministic run to run (W0, redone at 5dd3702) | GPU bit identity 58/58 and extras 8/8 equal across two runs. The AOV set was not rendered (scene missing) |
| Thread counts: CPU bit identity at `CPUJ=20` and `CPUJ=1`, against a base rendered at 4 | 58/58 each |
| ASan and UBSan, CPU-only, library instrumented: t0 and the extras at `-j 20` | t0 22/22 and extras 8/8. No ASan report; UBSan: only the two known `std::future` vptr false positives. Each render leaks at exit what the base leaks, except Embree's thread schedule and the library's 8 B `rtcGetDeviceError` slot on the four beam-map renders. The leak base is a 230e2ac ASan build; no 5dd3702 ASan base was built |
| Release (LTO) preset | t0 22/22, 58/58 and 8/8, bitwise against the base without LTO. 82 `-Wodr` warnings in Embree, the same set as an LTO build of 5dd3702 (W3 had 84 against 230e2ac). 30 `libsanders.so` exports, unchanged |
| Online fetch by full SHA from the private repository | configure rc 0; cloned c1f851b, clean |
| Dev preset with a copy of the user's `tests/` | the same 17 sources fail to compile as at W1 (230e2ac). Only `test_photon_map.cpp`'s error changes (open items). ctest 46/48; its two failures (the 17 sources, and `c_api_smoke`) are W1's |
| Renders without caustics, callgrind Ir (`worker_loop_`, one thread) | demo_fast_gi +0.004%, test_vdb_volume −0.037%. Images identical; both under the 0.1% bar |
| Restart, CPU: C API sessions at 128x96 16 spp, with and without the progressive preview, restarted mid-render and after the end | 6/6 runs. Restarted = fresh = main's images (18/18). Scenes: water-caustic, caustic-beam-test, volumetric-caustic |
| Restart, GPU: the same on two scenes, plus 69208fd's scenario (1024x768 32 spp, aborted three times as an IPR camera move aborts) | 4/4 runs plus the abort scenario. Restarted = fresh = main's images (18/18) |
| Restart, xpu | no warning or fallback. caustic-beam-test identical. water-caustic differs in 35 of 36864 values, as xpu does run to run at main (27890 between main's reruns) |
| Pin check | every gate build passed `pin.sh`; every log has the `pin:` line |

### Not run, or qualified

- **AOV gate (#2): not run.** It needs `wc/water_caustic_aov.sand` (sha256 54aafa6e9b8a…). The GPU
  bit-identity set's AOV renders (aovmix, aovmix_soft, misc_aov, demo_aovs) are identical, but that
  set is not this gate.
- **Multi-GPU (#6)** ran on 12-04 evening, after the eGPU was attached. xpu on both GPUs against
  main (`mgpu/report.md`): paired means and Welch pass. relMSE on _misc_caustic failed the 2 SE
  rule on seeds 1-8, in M2's favour (0.99943 ± 0.00024, z −2.40); it passed on seeds 9-16
  (z +0.58) and on all 16 pooled (z −0.98), and a main-against-main null shows the same deviation
  (0.99949 ± 0.00067). Welch's block KS p on _misc_caustic is 0.04, from too few small p-values.
- **Demo hashes (#3).** All 53 hashes are unchanged, but `demo_hash.sh` cannot exit 0 on either arm
  (main's two scenes above).
- **Peak RSS on classroom (#7)** has two pairs, so its 95% interval, [0.722, 1.073], is wider than
  the gate. Both pairs are below main (−66 and −87 MiB). The like-for-like measurement during the
  library fix gives 0.906 over three pairs.
- **ABBA (#8).** The GPU and xpu sets ran in a second timing session after a reboot (20:46-21:00
  on 12-04), as `timing/protocol.md` defines them, the change logged there. The 4070 had been lost
  at about 06:05 during the first session's CPU sets: its resume from the idle power state hung
  (a GSP resume timeout, then Xid 119, 79 and 154).
  - Two CPU scenes ran below the plan's spp to keep runs near 15 s: water-caustic 512² at 12 spp
    (plan 64) traced one pass of 1.36M photons, short of the 5M cap; classroom ran at 8 spp
    (plan 16).
- **xpu** is not bitwise deterministic at main, so it is gated statistically (#5, #5b) and by "no
  warning or fallback".
- **ASan's leak base** is 230e2ac's ASan build. The M2 run matches W5's M2 run on 29 of 30
  renders, and the 30th differs only by thread schedule, with equal totals.
- **W3 split.** The critic's W3a/W3b split was not made (an orchestrator decision): W3 includes
  the GPU's per-wave pushes.
- **Xid.** No Xid fell in a final-code GPU set.
  - The other workflow's tests raised Xid 31 and 43 (12-04, 02:42, 03:01 and 05:42-05:44), between
    M2's sets.
  - Three Xid 13 SKEDCHECK05 (co-tenant out of memory, 12-03 20:36-21:13) fell inside two M2 sets
    of the rebase workflow, which passed. The final code's runs supersede both.
- **Not repeated on 5dd3702.** The W4 and W5 messages cite CPU timings and an ASan run on 230e2ac.
  W7 reran ASan and timed the final code.

## Speed

### CPU ABBA

One timing session (`timing`, idle wait 0.7% busy), 05:54-06:09:
- `bench_ab.py --reps 4`, one warm-up, ABBA order, 20 threads, `OIDN_DEFAULT_DEVICE=cpu`, AC on,
  `platform_profile` balanced.
- The package went from 50 to 94 °C over cpu_caustic, 94 to 97 °C over cpu_nobeam and 72 to 89 °C
  over cpu_sc (its limit is 100 °C), so absolute times are thermally limited. The ratios are paired.
- The rule was written before the runs (`timing/protocol.md`): pass if B/A ≤ 1 + max(1%, the pair
  ratios' range).
- Every run had rc 0, and per-pass photon and beam counts were equal in all ten runs of each scene.
- Another workflow's process overlapped the end of cpu_nobeam (06:03:51-06:05:02). Its CMake CUDA
  probe (pid 926982) opened the idle GPU at about 06:05:00, and the GPU's resume from its idle
  power state hung: the SEC2-RTOS timeout at 06:05:30, then Xid 119, 79 and 154. Xid 119's "103 s"
  counts from the GPU's last RPC at 06:04:02, which completed in 43 ms. The set's last A run
  (06:04:54-06:05:02) had 11888 involuntary context switches against 5911-7527 in its other runs,
  and summed 5864 ms of caustics passes against 5485-5537 ms; that pair's 0.903 sets the scene's
  0.065 tolerance. Over the other three pairs (0.959, 0.969, 0.962) the ratio is 0.964 against a
  tolerance of 0.010, still a pass.

| Scene | done | bucket | caustics passes | tolerance |
|---|---|---|---|---|
| water-caustic 256², 32 spp | 0.932 | 0.926 | 0.963 | 0.028 |
| `_misc_caustic` 480x270, 64 spp | 0.961 | 0.912 | 0.996 | 0.020 |
| caustic-beam-test 384², 64 spp | 0.958 | 0.941 | 0.962 | 0.029 |
| caustic-beam-test, volume caustics off | 0.949 | 0.897 | 0.961 | 0.065 |
| volumetric-caustic 320x240, 32 spp | 0.926 | 0.913 | 0.949 | 0.013 |
| water-caustic 512², 12 spp | 0.912 | 0.905 | 0.957 | 0.029 |
| classroom 960x540, 8 spp, surface caustics | 0.962 | 0.927 | 0.995 | 0.036 |
| pav, surface caustics (deposits none) | 1.001 | 1.002 | 1.008 | 0.021 |
| mtlx, surface caustics (deposits none) | 0.996 | 0.996 | 1.013 | 0.028 |
| teapot, surface caustics | 0.955 | 0.948 | 0.994 | 0.043 |
| **Caustics passes summed over all CPU sets** | | | **0.972** (pairs 0.962-0.983) | 0.022 |

The values are B/A, M2 over main, as medians of 4 reps. All pass. On every scene that deposits
photons, the bucket time is 5-10% lower; it includes the photon and beam gathers. pav and mtlx,
whose surface caustics deposit nothing, sit at parity.

**The photon-side speed warning** came from W5's runs on 230e2ac with the old pin:
caustic-beam-test's caustics passes were 1.3-8.2% slower, and 5.6% without beams. The design
note's rule (§4.3) closes it by its rule 1: at the final pin, those passes are 4% faster, 0.962
with beams and 0.961 without. Candidates (b), the push path, and (c), the build grain, are
closed.

The new `-v 3` phases show where the library's photon build goes:
- caustic-beam-test: 1533 ms of a 5464 ms caustics-pass sum; the radius phase (Knn) takes 1005 ms
  of it;
- classroom: 632 ms, of which the radius phase takes 440 ms;
- water-caustic 1024² (W6's RSS run, under load): the radius phase takes 22.5 s of 27.5 s, 10.9 s
  of it in pass 4, a pass that takes 13.5 s there and 17.8-19.5 s at main.

Jarosz's pilot search (PLAN §5, Radii) is the M6 candidate for that phase.

### GPU and xpu

Same protocol and rule as the CPU ABBA, on the 4070 (`CUDA_VISIBLE_DEVICES` its UUID), after the
35 W fence; water-caustic 1024² 16 spp, _misc_caustic 480x270 64, caustic-beam-test 384² 64. No
Xid. B/A of the medians of 4 reps per arm; tolerance shown where B/A > 1.02:

| set | scene | done | bucket | caustic passes |
|---|---|---|---|---|
| gpu | water-caustic | 0.986 | 1.002 | 0.959 |
| gpu | _misc_caustic | 1.030 (tol 0.040) | 1.019 | 1.031 (tol 0.075) |
| gpu | caustic-beam-test | 0.955 | 0.995 | 0.944 |
| gpu | passes summed | | | 0.958 |
| xpu | water-caustic | 0.971 | 0.986 | 0.953 |
| xpu | _misc_caustic | 1.013 | 1.000 | 1.020 |
| xpu | caustic-beam-test | 0.962 | 1.000 | 0.952 |
| xpu | passes summed | | | 0.955 |

Every gated metric passes. _misc_caustic on the GPU (done 1.51 against 1.56 s) is within its
tolerance, 0.040, the pair ratios' range, but M2 was slower in all four pairs. xpu varies its
per-pass counts run to run in both arms, as at main. System time is 0.11-0.81 s higher a render,
likely the chunks' cost (inferred, not profiled; open item 1), and user time 3-8% lower. These
times include the interim interleave in the upload, which M3 removes.
`timing/analysis-gpu-xpu.txt` has every number.

## Memory

### Peak RSS (G-FINAL #7)

- Metric: wait4's `ru_maxrss` of the render's process tree, OIDN on the CPU.
- Pairs ran base then M2, one render at a time, under `heavy`.
- 95% paired-difference t interval, written as a ratio. Pass if its upper bound is ≤ 1.01, or "on
  the mean" if only the mean ratio is.
- Images were bit-identical across arms and reps in all 20 runs, with equal per-pass counts.
- MemAvailable stayed at or above 13.0 GiB (13368 MiB).

| Configuration | Pairs | M2/main | 95% interval | Paired difference (MiB) |
|---|---|---|---|---|
| water-caustic 1024², 64 spp, 4 photons/spp (5M cap), CPU | 3 | 0.825 | [0.786, 0.863] | −296, −309, −350 |
| caustic-beam-test 384², 64 spp, volume caustics, CPU | 3 | 0.840 | [0.818, 0.862] | −84, −88, −79 |
| classroom 960x540, 16 spp, surface caustics, CPU | 2 | 0.898 | [0.722, 1.073] | −66, −87 |
| water-caustic 1024², 64 spp, GPU | 2 | 0.836 | [0.792, 0.879] | −394, −378 |

### The chunk fix

Without it, W5's tree on 0.2 peaked 22-106 MiB above main on water-caustic (+4.7% to +7.8% on
230e2ac with the old pin). The cause was not the library's build, whose own peak is below main's
join. glibc's thread arenas kept freed pass deposits resident: probed on 230e2ac at render done,
M2's live memory was within 4 MiB of main's, and its arenas held 88 MiB more resident free
memory.

The library's 94f4cf6 fixes it. A pass now takes its deposits from 32 MiB chunks, glibc's largest
mmap threshold, so they are mapped and freed whole and never enter a thread arena (PLAN §7). MRS
needed no change.

**Its cost is system time.** The library-side measurement set a rule before measuring:
median stime(fix) − stime(no fix) ≤ 1% of the caustics-pass sum.
- It failed on water-caustic: +0.672 s against a 0.513 s limit, 1.31%.
- It passed on caustic-beam-test (0.75%), the same without volume caustics (0.13%) and classroom
  (0.73%).
- Pooled after the fact over every interleaved set, it also fails on caustic-beam-test (1.59%).
- The likely cause is the kernel zeroing the fresh chunks' pages on the tracing threads, about
  4.75 GB per water-caustic render. This is inferred, not profiled: perf is not installed.
- Wall time and CPU time (utime + stime) were not slower than without the fix.

Against main, in the CPU ABBA (reported, not gated):

| Scene | stime M2 − main | % of main's caustics passes | utime M2 − main |
|---|---|---|---|
| caustic-beam-test | +0.399 s (pairs +0.37 to +0.43) | 7.0% | −7.6 s |
| the same, volume caustics off | +0.281 s | 5.1% | −8.0 s |
| classroom | +0.165 s | 3.0% | −10.2 s |
| volumetric-caustic | +0.068 s | 2.9% | −10.9 s |
| `_misc_caustic` | +0.042 s | 0.8% | −5.6 s |
| water-caustic 256² | +0.039 s (pairs −0.32 to +0.39) | 3.4% | −9.4 s |
| water-caustic 512² | −0.127 s | | −14.8 s |
| pav, mtlx, teapot | within ±0.02 s | | |

Minor faults are 18-26% lower on water-caustic 256², caustic-beam-test and volumetric-caustic, and
4% higher on `_misc_caustic`. The extra system time is smaller than the saved user time on every
scene, and on every scene that deposits photons wall time and caustics-pass time are lower in the
CPU ABBA. The GPU and xpu figures are larger (up to +0.81 s, 13% of main's passes on GPU
`_misc_caustic`): see "Speed" and open item 1. In
the RSS runs (under load, not timings), M2's median stime was higher on caustic-beam-test
(+0.31 s), classroom (+0.23 s) and the GPU water-caustic (+1.59 s, 2.8% of its pass sum), and
lower on the CPU water-caustic (−2.14 s).

## Line accounting

`git diff --numstat 5dd3702..opencaustics-m2 -- src cmake CMakeLists.txt`: 25 files, +454/−826.

The plan named `230e2ac..`. After the rebase that range also counts main's 035d85d, 69208fd and
5dd3702 (48 files, +814/−1568), so the base is 5dd3702. README.md and CMakePresets.json add
+3/−3. numstat counts a rewritten line as one deletion and one addition.

| | Plan | M2 |
|---|---|---|
| Deleted | about 650 | 826 (484 of them in four whole files) |
| Added | about 240 | 454 |
| of which interim, removed in M3 | about 70 | about 80 |
| Net | about −410 | −372 |

| Deleted | Plan | M2 |
|---|---|---|
| `photon_map.{h,cpp}` | 205 | 205 |
| `photon_beams.{h,cpp}` | 279 | 279 |
| `photon_tree.h` (walk, `photon_query`, `kPhotonLeaf`) | 50 | 57 |
| `caustic_guiding.{cpp,h}` | about 115 | 108 |
| `photon_tracer.cpp` | about 20 | 39 |
| `path_pool.cpp` | about 8 | 50 |
| `render_engine.cpp`, `volume_integrator.cpp`, the rest | | 23, 13, 52 |

| Added | Plan | M2 |
|---|---|---|
| `caustic_maps.h` | about 90 | 125 |
| `render_engine.{cpp,h}` | about 30 | 74 + 9 |
| `caustic_guiding.{cpp,h}` (guide adapter) | about 35 | 73 |
| `path_pool.cpp` | (in about 40) | 65 |
| `volume_integrator.cpp` (beam functor) | about 30 | 43 |
| `photon_tracer.cpp` | | 12 |
| CMake | about 12 | 14 |
| the rest | (in about 40) | 39 |

Interim, removed in M3:
- `caustic_maps.h`'s `surface_photon` and `photon_beam`, 39 lines;
- `path_pool.cpp`'s two chunked upload interleaves, 39 lines (their hunks' added lines);
- `photon_tree.h`'s note on the kept `reservoir.h` include, 2 lines.

Why the additions are 1.9x the plan's (214 lines over):
- `render_engine.{cpp,h}`, 83 against about 30: the `-v 3` build stats, about 18 lines; the port of
  main's restart fix (69208fd: empty builds and `refresh_caustic_views_`), about 15; device and
  beam-map setup, about 16; the budget clamp and its warning, about 7;
- the guide adapter, 73 against about 35: the guide's build, with the check and warning when a pair
  has no share in float, 15 lines; the device's `CausticPair` copy from the guide's pairs, 4; and
  about 25 of main's lines rewritten or realigned (signatures, loops, members), which numstat also
  counts as deleted;
- `caustic_maps.h`, 125 against about 90: its interim part is 39 lines against the plan's about 45,
  so the rest, 86, is about 40 over: the header comment, includes and blank lines, about 30, and
  `pick_photon`'s fill of the `PhotonQuery` that `caustic_estimate` reads, about 10;
- `path_pool.cpp`, `photon_tracer.cpp` and the rest, 116 against about 40: the two upload
  interleaves, 39 against the plan's about 25, and main's lines rewritten for the per-wave push and
  the library's views;
- the beam functor, 43 lines against about 30.

The deletions passed the plan's mostly in `path_pool.cpp` (50 against about 8) and
`photon_tracer.cpp` (39 against about 20), whose upload, wave readback and join code was rewritten
as well as removed, and numstat counts a rewritten line on both sides.

## Library changes M2 needed

On m2-lib, after main f0e7410. Each change was reviewed, and each was gated by ctest with warnings
as errors. Lines are source / tests.

| Change | Commit | Lines | Why |
|---|---|---|---|
| L0: gate scripts in `migration/mr-sanders/scripts` (bit identity with one binary, extras, demo hashes, exact peak RSS, callgrind, pin check, `gc.sh`, `modules.sh`) | 6f23461 … c1f851b | migration/ +715 / −53 | MRS git-ignores its scripts; the gates need pinned copies |
| L1: an embedding host's own `TBB::tbb` and `embree` targets are used | cb90600, 37bbb26 (docs) | 4/3, 32/2 | MRS's static level-4 Embree must be the one the beam map links |
| L2: `BeamMap::size()` and `generation()` | 6b6f16b | 9/2, 24/1 | the GPU upload decides by generation (`BeamMapDesc` was already on main, 667bc3b) |
| L3: `beam::Header` gains 16 host bits, 28 to 32 B; `CSK_VIEW_VERSION` 2 | fdcda1f | 12/4, 24/2 | MRS's refracted flag, so a beam stays 64 B with `csk::RgbBeam` |
| L4: `add_feedback` takes a CUDA `unsigned long long` table, from any thread | eb3d31e | 21/12, 6/3 | critic gap: LP64 makes it a different type from `uint64_t`; MRS copied it |
| A beam build sets `csk_reserved` | c145410 | 6/3, 7/2 | a C host's unset bytes reached the view |
| Pass deposits in 32 MiB chunks, freed whole | 94f4cf6 | 182/49, 233/27 | the RSS excess (see "Memory"); also fixes a `bad_alloc` handler bug |
| Bench push cases | 129190c | bench +81 / −15 | times the pass's appends from every CPU |
| GoogleTest's archive pinned by sha256 | 95c5b50 | 1 | follow-up from M1b |
| PLAN §7: 0.2 holds the 32 B beam header | 01b684e | | |

In all, `include src CMakeLists.txt cmake` +233/−71 and `tests` +325/−35. The plan estimated
L1-L3 at about 40 source lines, and they added 28; the rest is the unplanned L4, c145410 and the
chunk fix (182 of them). Library tests pass 140/140 under GCC and Clang, and ASan and TSan pass at
94f4cf6. The CUDA tree was not rebuilt after 94f4cf6, which changes host code only.

## Deferred to M3

- **The device-shared code**, deleted when the `.cu` programs call `csk::optix`, `csk::beam` and
  `csk::gpu` (PLAN §10.1, §10.2). The plan estimates 400-500 more lines:
  - `SurfacePhoton`, `PhotonBeam` and MRS's `PhotonMapView`;
  - the pick weight, `beam_estimate` and `BeamSum`;
  - `quantize_visibility`, the guided emission and the MIS equations;
  - `BoxAccel`.

  M3 keeps `seen_luminance` as the host's weight functor, which it already is on the CPU.
  `caustic_lookup.h`, the photon walk, `photon_scatter` and the sampler, and `caustic_tags.h`'s NEE
  and background weights stay in the host (PLAN §2).
- **The interim code:** `surface_photon`, `photon_beam`, the two upload interleaves and
  `photon_tree.h`'s `reservoir.h` note.
- **Comments in device sources** that name host code M2 deleted:
  - `shade.cu:349` and `:369` (`photon_query`);
  - `march.cu:85` (`photon_beams.h`);
  - `trace.cu:780` (`photon_beams.cpp`).
- **The CPU photon emission.** The CPU keeps MRS's emission, which `shade.cu` shares, so that two
  emission implementations are never live at once.
- **Gates:** M3's own GPU, xpu and multi-GPU gates, of its device code.

## Intended differences from main

The bitwise gates do not exercise these.

1. **Casters with empty bounds** (W2, `caustic_tagging.cpp:109`). Such a caster has an infinite
   radius and a NaN centre, for example a caster-flagged object with no primitives. Main tags it;
   the library refuses it, so M2 does not tag it. A scene with one splits its photons over the
   other pairs and renders differently from main. No such scene was rendered.
2. **The pass is clamped to the budget** (W3). Under the device's AUTO budget (max(RAM/4, 1 GiB)),
   a pass holds at most (budget − held bytes) / (3 × 56 B) photons. The clamp warns once.
   - Where the budget sits at its 1 GiB floor (about 4 GB of RAM), or `max_photons_per_pass` is
     raised, M2 traces fewer photons than main, and its caustics are noisier.
   - It never binds on this laptop at the 5M cap.
   - It was verified only on 230e2ac with the 35dbb20 pin, through a 4 GB `/proc/meminfo`
     bind-mount: 6.39M of 10M traced, one warning. That was before beams drew on the same budget
     and before the chunk fix.

## Open items for the user

1. **The chunk fix's system time.** Accept it, or not. The pre-registered rule failed on
   water-caustic (+0.672 s, 1.31% of its passes, against the build without the fix). Against main,
   in the CPU timing session, M2's system time is up to 0.40 s higher, on caustic-beam-test: 7% of
   main's caustics-pass time there, and wall time, user time and the caustic passes are faster on
   every scene that deposits photons. On the GPU and xpu, system time is up to 0.81 s higher
   (water-caustic on the GPU) and up to 13% of main's caustic passes (_misc_caustic on the GPU,
   +0.13 s); user time is lower everywhere, and _misc_caustic's wall time and passes are 1-3%
   slower, inside tolerance. Peak RSS is 10-18% lower. Removing the cost means reusing chunk
   pages across passes (as `take()` already keeps one chunk for a pass's next fill), which holds up
   to a pass's deposits resident between passes, against the RSS gain; that is not measured.
   Recommended: accept.
2. **The photon-side speed warning is closed** (rule 1 passed, see "Speed"). Nothing measured
   slower beyond tolerance:
   - the CPU ABBA's only point estimates above 1.00 are pav (1.001-1.008) and mtlx (caustic
     passes 1.013), which deposit no photons;
   - callgrind counts +0.004% on demo_fast_gi;
   - outside the timing window, under load, classroom's caustic passes summed 7.9% longer in the
     RSS runs (15.5 against 16.7 s, as the load rose from 15 to 37), and the ABBA times it at 0.995;
   - on the GPU and xpu, the point estimates above 1.00 are _misc_caustic's (GPU 1.019-1.031, xpu
     1.013-1.020) and water-caustic's GPU bucket (1.002), all within tolerance.
3. **The user's local `tests/`.**
   - `render/test_photon_map.cpp` already failed to compile at 230e2ac against the old API. It now
     stops at its include of `photon_map.h`, which W4 deletes.
   - `render/test_photon_beams.cpp` is already commented out in `tests/CMakeLists.txt`. It includes
     `photon_beams.h`, which W5 deletes.
   - `c_api_smoke` fails as it did at W1 on 230e2ac: `test_sphere.sand` names the removed
     dielectric shader.
   - The library's `tests/test_pass_map.cpp` and `tests/mrs/*_ref.h` cover the two photon tests.
     The two entries can be dropped.
4. **An empty build still takes a radius.** The library refuses a radius of 0 even for an empty
   pass. So MRS's `restart()` builds its empty maps with `Radius::knn()` (whose maximum defaults to
   `FLT_MAX`) and `FLT_MAX` for the beams. A `clear()` on `PhotonMap` and `BeamMap`, emptying the
   map and bumping its generation, would make that one obvious call. This is a candidate for M3.
5. **CI.** The all_platforms run (Windows and macOS, `workflow_dispatch`) is owed before the next
   tag. 94f4cf6 adds glibc-specific behaviour behind a guard, and review W6L-1 found a non-glibc
   compile break in the test's guard.
6. **The memory budget.** Keep AUTO with the clamp (intended difference 2), or use no budget, as
   main does. Before a later tag, re-run W3's 1 GiB check on c1f851b.
7. **The decisions M2 made, for the user to confirm:**
   - the M2/M3 deletion split (PLAN §10.1);
   - L3's host bits rather than a 36 B MRS beam record;
   - MRS's own RTCDevice for the beam map;
   - the CMake floor of 3.25;
   - the interim GPU interleave until M3.
8. **Landing.** `opencaustics-m2` lands on MRS main only after the user reviews this report. Every
   gate but the AOV set has passed (#3 and #7 as qualified above). The branch is local and has not
   been pushed.
9. **The machine.** The 4070 fell off the bus at 06:05 on 12-04, the same signature as on 12-02
   (Xid 119, 79, 154). It failed to resume from its idle power state
   (`nv_pmops_runtime_resume` → `gpuGc6Exit` → `kgspWaitForRmResumeDone`) when a process opened
   it. Keeping the dGPU out of runtime suspend during sessions (root: `power/control` = on, or
   `NVreg_DynamicPowerManagement=0x00`) should avoid that resume path (untested).
10. **Earlier notes that main has made stale.** The two MRS bugs the previous handoff recorded are
    fixed on main:
    - 035d85d: the C API's `SANDERS_STATE_DONE` numbering;
    - 69208fd: restart() now builds both maps empty and clears the device tables.

    M2 carries 69208fd's behaviour. Its restart gate compares restarted, fresh and main's images,
    not 230e2ac's.

## Evidence

Under `~/Documents/oc-work/out/` (local):
- `m2e/W6`, `m2e/W6fix`: W6's G-C, G-G, the `-v 3` restart check and the RSS early warning;
  `README.txt` indexes them.
- `m2e/restart-cpu`, `m2e/restart-gpu` (`run.W6fix.out`): the restart gates.
- `m2e/W7`: the GPU caustic list, demo, registers, xpu statistics and `aov_not_runnable.txt`.
- `m2e/W7cpu`: thread counts, t1, ASan/UBSan, LTO, fetch, dev preset and callgrind.
- `m2e/rss`: the RSS gate, with `protocol.md` and `gate.out`.
- `m2e/timing`: the ABBA, with `protocol.md`, `analysis.txt` (CPU), `analysis-gpu-xpu.txt`, every
  run's `-v 3` log and the kernel log of the GPU loss.
- `mgpu`: the multi-GPU gate, `report.md`, with the copy bandwidths and peer access.
- `m2e/BRfix`: the branch review's fixes and old-to-new SHAs.
- `w6lib/measure/results.md`: the chunk fix measured in MRS, including D4.
- `m2d`: the rebase and the GPU base at 5dd3702.
