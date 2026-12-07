# mr-sanders migration gates (snapshot)

The scripts and inputs the M2 and M3 gates use (PLAN.md §10). mr-sanders git-ignores
`scripts/`, `tests/` and `scenes/`, so its commit does not pin them; these copies and
hashes are the versions the gates use. They are private to the migration: deleting
them later would leave them in history, so M8 publishes a history filtered of
`migration/` (`git filter-repo --invert-paths --path migration`).

Taken from mr-sanders at 230e2acd9eb4641835e9e07990481e8f2d140881 on 2026-12-02.
Copy `scripts/*` into the checkout's `scripts/` and run them from the checkout root:
`verify.py`, `bench_ab.py`, `modules.sh` and `gc.sh` find the tree from their own path,
the others from the current directory. Once t1 is re-recorded in a checkout (below), copy
only changed scripts there, never `verify_manifest.json`.

| Script | Gate |
|---|---|
| `verify.py`, `verify_manifest.json` | t0 bitwise battery (22 scenes) and t1 bands |
| `bench_ab.py` | ABBA render-time medians (M2 added the caustic preset and metrics) |
| `measure_peak.py` | peak RSS, polled (M2 gates on `peak.py`'s exact peak) |
| `relmse.py`, `vart.py` | paired-seed error and Var·t for the statistical gates (xpu, multi-GPU) |

M0 took `bench_ab.py` at 472bb3e2…4ba8; every script's current sha256 and usage are
at the end.

M2 adds the scripts mr-sanders' GPU guiding and ADRR commits (5bc66a9, 230e2ac) were
gated with, copied on 2026-12-02 from `~/Documents/pg-work` (these are the originals'
hashes, `sha256sum -c` there):

| Script | Gate |
|---|---|
| `bitid.sh`, `r.sh`, `cmp.py` | the 58 bit-identity files (29 renders, two binaries) |
| `regs.py` | OptiX registers, stack and spills |
| `arms.sh`, `means.py` | paired-seed images and their mean ratio |
| `cfg.sh`, `build.sh` | the offline Release build |
| `aov_arms.sh` | the 168 caustic AOV files |

```
7fc4e9cb5828ee9b184e15bdcd20be4020208a326d6b215e528b8aa9b4fc974e  gmerge/scripts/bitid.sh
5e05693e31341d214118252de47e8b4c9f1f37d9ff14f6b88d7091e3389b6b3b  gmerge/scripts/r.sh
d7ba8b6e7744f5e9bd77c1b4a2e9070225b0449b3236a240de88d0827a8ec2cb  gmerge/scripts/cmp.py
432d56400855078297c28150f5225b1b7a040c1e0a4932c7f40e26518161bd4b  gmerge/scripts/regs.py
1d08294153c6c58449af03b9ab0d5f6bd982246b070a9a1453e280ec3a968d6f  gmerge/scripts/arms.sh
f6a32f0301cecc6a883e9477f00215c24e584d3171615d8614277afccad4b548  gmerge/scripts/means.py
73d8e526c844393d9f0829f1761df6a688d6b23e9e8e38cb6d7ed915de9a8b9f  gmerge/cfg.sh
ce8884c85fff79d76b46153b5eb7774cef67ad55b19754344456ecb3694d0654  gmerge/build.sh
293bf561ab192f079f0288482dcd8aedf542257a8bea2dab1a881a404432f869  gprobe-runs/vol/scripts/aov_arms.sh
```

Their paths and GPU are now environment variables whose defaults are this machine's,
so no run edits a script:

| Variable | Default | Used by |
|---|---|---|
| `SCENES` | `scenes` (the checkout's) | `bitid.sh` |
| `CW` | `~/Documents/caustics-work` (volc and the review scenes) | `bitid.sh` |
| `CLASSROOM` | `~/blend-corpus/exp/classroom_night/classroom_night.sand` | `extras.sh`, `bench_ab.py` |
| `VOL` | `~/Documents/pg-work/gprobe-runs/vol` (the AOV scene and frozen field) | `aov_arms.sh` |
| `DEPS`, `OSL` | the probe build's `_deps`, the OSL toolchain | `cfg.sh` |
| `GPUS` | the RTX 4070 Laptop's UUID (`aov_arms.sh` named the 3090's, now gone) | GPU renders |
| `CPUJ` | 4 | `r.sh`'s CPU threads |
| `WRAP` | none | a prefix for every render, e.g. a lock on a shared machine; `gc.sh` ignores it and sets it to `HEAVY` and `tw` |
| `OW` | `~/Documents/oc-work` (the builds, `base-out` and its `tools/tw`, `verify-home`, `out/`, `ir/`) | `gc.sh`, `modules.sh --ir` |
| `OPENPGL_SRC` | `~/Documents/pg-work/openpgl-fluence-snap` | `modules.sh --ir`'s `cfg.sh` |
| `HEAVY` | none | a lock for `gc.sh`'s renders and `modules.sh --ir`'s builds |

`cfg.sh SRC BUILD OPENPGL_SRC` configures a checkout offline. Where the checkout pins
OpenCaustics, it builds it from `CSK_PIN` (default `~/Documents/oc-work/oc-pin`) only once
`pin.sh SRC` has checked that `CSK_PIN` is a clean checkout of the full SHA the checkout's
`FetchContent_Declare` gives the library as `GIT_TAG`, since a source dir bypasses
`GIT_TAG`. `build.sh BUILD` repeats the check on the cache's source dir before every
build, so an edited or moved pin cannot be built. Every M2 build uses these two, never
gmerge's originals, which check nothing, and passes no `-DFETCHCONTENT_SOURCE_DIR_` for the
library itself: `cfg.sh` adds it, under the name the checkout declares (`causticskit`, or
the old name in a commit from before mr-sanders took the new one). Any other configure
with it (the LTO preset, say) runs `pin.sh` first. Each gate log keeps the `pin:` line.

`build.sh` builds the OptiX modules, if any, then `TARGETS` (default `sanders-render`;
empty, the modules alone). It deletes `BUILD/source.tree` as it starts and, once a build
that includes `sanders-render` succeeds, writes there the git tree it built, tracked edits
included (`git stash create`, which writes no ref but may write the index; if it fails, as
when another git process holds the index lock, `build.sh` warns and writes none).

`gc.sh NAME [STEPS]` runs G-C's steps 2-5 on the CPU for `OW/build-m2` (or `BIN`) into
`OW/out/NAME`: t0 against `build-base`, the bit-identity set and extras against
`base-out`, and `modules.sh` against `REF/modules`; it ends with one line per step and
exits 1 if any failed. M2's base is mr-sanders 5dd3702, whose device code differs from
230e2ac's (its comparisons, lane.h, lane_not and sample_lobes' loop), so `REF`, an
absolute path, defaults to its references, `OW/out/5dd3702`; `base-out`, rendered at
230e2ac, stands, as 5dd3702 renders it bit for bit. `modules.sh BUILD OUT [REF]` hashes
the device code a build embeds (every OptiX module, the device gate's PTX, the OSL bitcode
and the CUDA kernels' PTX) and exits 1 unless it equals an earlier OUT's (`gc.sh` passes
`REF/modules`). W4 moves header lines, which the PTX's `.loc` lines and OptiX-IR built
with `-lineinfo` record, so from W4 on `NOLOC=1` compares the PTX without them and the
bitcode, and adds `gc.sh`'s step `ir`, `modules.sh --ir HEAD`: HEAD exported to
`OW/ir/src`, one path for every arm, `-lineinfo` dropped, and its OptiX modules built
there by `cfg.sh` and `build.sh` and compared with `REF/ir`. `--ir REV` refuses unless the
checkout has no uncommitted tracked change and `BUILD/source.tree` (default `OW/build-m2`;
`gc.sh` passes the candidate's) is REV's tree and newer than `BUILD/apps/sanders-render`,
which a relink after `build.sh` is not, so the IR it certifies is the commit the other
steps rendered. From W4 on, a gate run commits, runs `build.sh` on the build dir (a no-op
build suffices), then `NOLOC=1 gc.sh NAME`; uncommitted tracked edits make `--ir` refuse
by design.

The manifest's t0 hashes and t1 bands predate the scene files at 230e2ac, so:

- t0 compares against the pre-migration build:
  `python3 scripts/verify.py t0 --vs <pre-migration build>/apps/sanders-render`.
- t1 is re-recorded on the pre-migration build before M2 gates on it:
  `python3 scripts/verify.py t1 --update --bin <pre-migration build>/apps/sanders-render`.

Binary paths given to `verify.py` and `bench_ab.py` must be absolute: they run the
renderer from a cache directory.

`bench_ab.py`'s default scenes do no photon mapping; with
`--extra "--set options.surface_caustics true"` those with caustic casters do.
`--scenes caustic` times caustics at 4 photons a sample: mr-sanders dc89ecc's set
(water-caustic 256² at 32 spp, `_misc_caustic` 480×270 and caustic-beam-test 384² at
64 spp), volumetric-caustic 320×240 at 32 spp, water-caustic 512² at 64 spp, whose passes
reach the 5M-photon cap, and classroom 960×540 at 16 spp. `--spp` and `--res` resize a
scene without an edit: W0 sizes each run to about 15 s from the base's times, keeping at
least 9 spp so two photon passes run. Each run reports `bucket rendering`,
`render done in` and, at `--verbosity 3`, the summed ` caustics pass ... ms`;
`--metric name=regex` adds another sum (the library's build seconds, once the log has
them), and each later arm gets its per-rep ratios to the first (the ABBA pairs).
`--verbosity 3` arms mr-sanders' stage profiler (two rdtsc a scope) in both arms.

Renders without caustics change only by code layout and inlining, below ABBA's ~1%.
`cg.sh OUT SCENE W H SPP A=BIN_A B=BIN_B` compares their instructions instead, as
mr-sanders 230e2ac did: callgrind Ir inclusive of `RenderEngine::worker_loop_` (the main
thread's clock polling varies with wall time), one CPU thread, seed 5, plus whether the
images are identical. On 230e2ac's door_fog profiles its parse gives the commit's
numbers. Run it on a surface scene (`demo_fast_gi`) and a volume scene
(`test_vdb_volume`, or door_fog) at a tiny resolution.

`peak.py <command...>` runs `measure_peak.py` and adds `MAXRSS_KB`, the exact high-water
RSS of the process tree (wait4's `ru_maxrss`), which the 50 ms poll can miss: a 400 MB
spike freed within the poll reads 9.7 MB polled and 409 MB exact. The RSS gate reads
`MAXRSS_KB` (the poller's own ~12 MB is below any render's). A lock wrapper goes outside
it, `heavy peak.py BIN ...`, since the poll reads its direct child.

## Caustic scenes, bitwise against the pre-migration build

| Scene | sha256 of the `.sand` | Gate renders with |
|---|---|---|
| `scenes/water-caustic.sand` | 01f563e70cf9f1ecd6ccc379766745c5fb5e561d09ce74e54a413f2d1c7f50a6 | |
| `scenes/_misc_caustic.sand` | a4fe27ddb83842d78b569f99a1cb62e1f7538a1f38d198ad2c4264bc755d7fd2 | |
| `scenes/caustic-beam-test.sand` | 8d78186ffdc3a27633f5b190dfca394fbc083f8780306aa8aa2f0e30ec9a234c | |
| `scenes/volumetric-caustic.sand` | 37f31346ee0c5a827f97a9d14e0ec709c6e9419ae4195a08e189d80043443e3c | |
| `scenes/teapot-full.sand` | e79e75ddc10d0224e1dfd1ed634676aad436bbd20689a3481644288bba4ec81e | `--set options.surface_caustics true` |
| `scenes/test_dispersion.sand` | dc98221a46d29728abcb8f51058bf7b4a2509188ba7c85aeeee8edf977f234ef | `--set options.surface_caustics true` |
| `scenes/test_transp_split.sand` | 8e9db5f13a44fff7502694879191df246656c92ee570a97f5879dcd388e42812 | `--set options.surface_caustics true` |
| `~/blend-corpus/exp/classroom_night/classroom_night.sand` | 456a4cc79a8c846b2a830149dd160e7b397cef2934369fa67cd116ecbe252249 | `--set options.surface_caustics true` |

The three mr-sanders scenes in the bottom rows ship with photon caustics off. Classroom
is outside the mr-sanders tree. The gates use `exp/classroom_night`, a relit export of
2026-12-01: the unmodified `b7/classroom` (sha256 386b4bcc…35184) fails at 230e2ac, its
exported OSL older than `sanders_openpbr`'s signature (`render failed: 75 error(s) in the
scene`). Both set Cycles' `caustics_reflective`/`caustics_refractive` but not the photon
solver.

The pre-migration build runs with the FTZ/DAZ mode of the library's tasks (PLAN.md §5);
mr-sanders already sets it on every TBB worker (`FpEnvObserver`).

## GPU demo hashes

The 53 `scenes/demo_*.sand` listed with their sha256 in `demo_scenes.sha256`, rendered
on one GPU by the pre-migration and migrated builds at 320×240 and 8 spp with
`-dw -dp -v 0 --set options.device gpu`, compared by `iinfo --hash`.
`scripts/demo_hash.sh BIN OUT [LIST]`, run from the checkout root, checks the list,
renders them and writes `OUT/hashes.txt`, failing if a scene gave no image, its device
failed or fell back to the CPU, or it was interrupted (its line ends `fallback`;
mr-sanders only warns, even at `-v 0`, and exits 0), so a GPU lost mid-run or a killed
render cannot pass for a hash change; two runs compare by `diff`. LIST defaults to the
`demo_scenes.sha256` beside the snapshot's `scripts/`; a copy in a checkout passes it.
M2's commits must keep these hashes (PLAN §10.3; §0.3: the host and device photon
structs change together).

## Bit-identity set and caustic extras

`bitid1.sh DEV OUT BIN` renders the 29 bit-identity images with one binary, so the
pre-migration build renders them once per device and each candidate is compared with
`cmp.py BASE OUT`; `bitid.sh` is the same with two binaries. They are 22 checkout scenes
at 192×108 and 8 spp (4 for `demo_volume_motion_blur`; surface caustics on for
`_misc_teapot`, `test_dispersion`, `demo_hair` and `demo_osl_glass`), volc at 192×108,
three review scenes at 160×160 (caustic AOV files), and `_misc_caustic`, `water-caustic`
and `caustic-beam-test` at 128×96 and 64 spp (three photon passes), all seed 5.

`extras.sh DEV OUT BIN` adds what that set does not trace, at 16 spp (two photon passes:
the guide's update and per-pass maps) and seed 5:

| Render | sha256 of the `.sand` | Settings |
|---|---|---|
| `scenes/teapot-full.sand` | e79e75ddc10d0224e1dfd1ed634676aad436bbd20689a3481644288bba4ec81e | 192×108, surface caustics |
| `scenes/test_transp_split.sand` | 8e9db5f13a44fff7502694879191df246656c92ee570a97f5879dcd388e42812 | 192×108, surface caustics |
| `~/blend-corpus/exp/classroom_night/classroom_night.sand` | 456a4cc79a8c846b2a830149dd160e7b397cef2934369fa67cd116ecbe252249 | 480×270, surface caustics |
| `scenes/water-caustic.sand` | 01f563e70cf9f1ecd6ccc379766745c5fb5e561d09ce74e54a413f2d1c7f50a6 | 256×256, 4 photons a sample |
| `solver/review/scenes/mb_sphere.sand` | 39d9563ba46911299ade3e7ad3bc4788d75c8226ce863663eea8c6c0695febba | timed photons |
| `solver/review/scenes/mb_track.sand` | 8bb59959bf1b7501c0784fbc9b7c2310b78cdeb21def5a9632956ee0041c3b6e | timed photons |
| `solver/review/p2r1/scenes/beam_mb_soft.sand` | f7688b56b1e01d09c43627192a78dafb2ee242f7ea6b80cb53c66d356c3d3f3c | timed beams, varying window |
| `exp/atm/nf_on.sand` | b41aa0f2d2d92dac3116325154bdceee084a2e08d51e36d01d94bb6caf1acc39 | 256×256, photons through an atmosphere |

The last four and the bit-identity set's out-of-tree inputs are under `CW`
(`~/Documents/caustics-work`); `CLASSROOM` overrides classroom's path. The others' sha256:

```
5ef181e5074e7a0648c0f4d27aa147cb04c8e3f4f0c369ffaffc84cabd63c7ca  exp/volc/volc.sand
915b7a8d48b4e1b53ef49d6e5a6e0634ac5665a7351aad7116788bd66dad7bf2  solver/review/scenes/aovmix.sand
9ad5d4b55ef9666524e6ec8af7203afc3018322c9bb31d3856ba36957fb0b840  solver/review/scenes/aovmix_soft.sand
e08e2d96478d826f2cbc8578e3c79cd56164ef4fd8d4ffc900ffbf1fac42762b  solver/review/scenes/misc_aov.sand
6ea2c42cdddb03f80c19fa0d39ed90b2fc4225d8844410573c67b3481ba9179b  scenes/_misc_teapot.sand (checkout)
f8e3220a425e1cd3c2fcd7a68a5ee45f8a6c32ec1ac0bd2fae4fab9bd688c1a9  scenes/test_vdb_volume.sand (checkout)
833b4443a502e15a005508a1ec23aa1e0a877297f715870428891fa7866986fc  scenes/test_image.sand (checkout)
54aafa6e9b8ab66011889c08ace7e8d26654427daa8d05990a99d5d38909647b  wc/water_caustic_aov.sand (VOL, aov_arms.sh)
```

The bit-identity set's other checkout scenes are in `demo_scenes.sha256` or the caustic
table above. `r.sh` writes each render's `scene.sha256` beside it, so a cached base
records what it rendered, and removes the directory's old EXRs first. It fails if the
render failed, was interrupted (on SIGINT or SIGTERM mr-sanders logs
`interrupted - writing partial render`, saves the partial image and exits 0) or never
logged `render done in` (it renders at `-v 3`), or, on gpu or xpu, a device failed or
fell back to the CPU; it then deletes the render's EXRs, so a failed render leaves none
for `cmp.py` to pass. `bitid1.sh`, `extras.sh` and `bitid.sh` exit 1 if any of their
renders failed. `cmp.py` compares the files on either side, names any missing from one,
and ends with `identical N/M`, exiting 1 unless all M are identical. A scene that failed
in both leaves neither file, so a gate also asserts the count: `identical 58/58` for the
bit-identity set, `8/8` for the extras.

The caustic AOV gate is the unguided arm only, 24 seeds of 7 files (168):
`aov_arms.sh BIN OUT gpu 8 25 48 U`, then `cmp.py BASE/gpu_U OUT/gpu_U`, which must end
`identical 168/168`. BIN is from mr-sanders 81275e4 or later, whose `options.guiding` takes
`off` and `on` (a bool before); no such build reads the frozen field yet, so only `U` runs.
`aov_arms.sh` exits 0 only if every seed finished on its device (a guided arm's from the
frozen field); a seed that failed, fell back or was interrupted moves whole to
`OUT/<DEV>_<ARM>.failed/s<k>`, where `cmp.py` does not look, and a rerun renders it again.
The statistical gates' `arms.sh` exits 0 unless a run failed, fell back or was interrupted
(`r.sh`'s tests); that run's image is renamed `s<k>.exr.flagged`, which `means.py` does not
read and a rerun renders again. Other warnings (a scene's unknown parameter, a volume
march's step cap) are printed, and their images kept.

## Usage and sha256

| Script | Usage |
|---|---|
| `verify.py` | `verify.py {t0,t1,furnace,all} [--bin BIN] [--vs BIN] [--update] [--scenes S]` |
| `bench_ab.py` | `bench_ab.py --arm NAME=BIN[::ARGS][@@ENV=V,...]... [--reps N] [--scenes LIST\|caustic] [--spp S=N,...] [--res S=WxH,...] [--verbosity N] [--metric NAME=REGEX]... [--extra ARGS] [--keep]` |
| `measure_peak.py`, `peak.py` | `peak.py <command...>` |
| `relmse.py`, `vart.py` | `--scene S --spp N --config NAME:ENV=V...` (their docstrings) |
| `r.sh` | `r.sh BIN DEV SCENE OUT [args...]` |
| `bitid1.sh` | `bitid1.sh DEV OUT BIN [args...]` |
| `bitid.sh` | `bitid.sh DEV OUT BIN_A BIN_B [args...]` |
| `cmp.py` | `cmp.py A B [GLOB]` |
| `extras.sh` | `extras.sh DEV OUT BIN [args...]` |
| `demo_hash.sh` | `demo_hash.sh BIN OUT [LIST]` |
| `aov_arms.sh` | `aov_arms.sh BIN OUT DEV SPP K0 K1 [ARMS]` |
| `arms.sh` | `arms.sh OUT SCENE W H SPP SEEDS ARM=BIN:DEVICE:GUIDING[:ARGS]...` |
| `means.py` | `means.py A B [BLOCK]` |
| `regs.py` | `regs.py LOG...` |
| `cg.sh` | `cg.sh OUT SCENE W H SPP NAME=BIN...` |
| `cfg.sh` | `cfg.sh SRC BUILD OPENPGL_SRC [cmake args...]` |
| `build.sh` | `[TARGETS=...] build.sh BUILD [JOBS]` |
| `modules.sh` | `[NOLOC=1] modules.sh BUILD OUT [REF]`, `[BUILD=...] modules.sh --ir REV OUT [REF]` |
| `gc.sh` | `[NOLOC=1] [REF=...] gc.sh NAME [STEPS]` (STEPS from `t0 bitid extras modules ir`) |
| `pin.sh` | `pin.sh SRC [PIN]` |

`cd scripts && sha256sum -c`:

```
95855fc7324c8312b0a55669b2ee8b7d503b900075e8f09a7504aab2568dd43e  aov_arms.sh
83bcc241fca82a509775692c033c3edc06d981c4169d6a9326ca9f725e63e030  arms.sh
4c2a4540a85525531393139b75469510c20e03c4f5c5b89c5d9ebf65ffdc92d3  bench_ab.py
a88457143b1eb5ca84dded9e82e68c056aec0bfbaf68fa33c843d6bff2bcf0b7  bitid.sh
451802e37dc869bd399f7394c6bdafda00c00e4d9711361828412a5dcf1b344e  bitid1.sh
e4aee53b46db3f078663f93f2cfad815ee2d7b8e5228c714fd2ec0e5187ccaa6  build.sh
0fae89cd0cfbb6eaf7d0663030a2ef51ee49248fd10423e0aef7b9229fd3c565  cfg.sh
e44fb4565fb30876328b71beb8da6a179998ea8a200dda73a21c466dc4f5e42c  cg.sh
c9ed3eec83e57e3ea26cd848e6d4161f159732dd0e5a489857c69c5a04c13eba  cmp.py
28c7bc088ce43e0ccd8f613e832edb8f57015526227460168d204a6664132307  demo_hash.sh
3329179bef5ef99a2a100feddedb1dc987ea890ff15a37d19687da04660d48f3  extras.sh
c3b2d8f1b4b919b7e7d05d371fef18d91a71a2bba9973896dae5e4d567b34b49  gc.sh
f6a32f0301cecc6a883e9477f00215c24e584d3171615d8614277afccad4b548  means.py
626a70942b86593a7bd34a9733426378d31e3b64b7a1c69395a72e4621a7dd5f  measure_peak.py
86fba1e02809edb698ad7749be33aded81c6e5be72fe8964683c085a7684340b  modules.sh
fa02e20ab6796b06451e9173cb1dcdd435ae05b4303d4fe918f1d6b14aacbc78  peak.py
b24c484a2d8260a0a7eafd3934908d8ef220be57cc0cebaf68fdcb2b1c91d43b  pin.sh
952917c3a77eabc0f7b717332b9c958c5ea18a1c3c80f91b3922c9cac973ae3d  r.sh
432d56400855078297c28150f5225b1b7a040c1e0a4932c7f40e26518161bd4b  regs.py
37ff879bc79745d1324eae8ac92b1478fe0b06114bf904f6016792d427678f16  relmse.py
fc61a15fce3cc178d0798c202ef2e477531b46ffdb20a3b738ad8cc13ea6b3ee  vart.py
d771caec4b068a92527f029e93f6d2f17a09236c40c26e96af5fe1dfbd0e9e23  verify.py
b5cd620063843dabf5610f034f785ed06132d6cf95783cb0412cc1727c1aea4c  verify_manifest.json
```

## Tests

M1 repairs `tests/render/test_photon_map.cpp` (sha256 5f5848c9…2fbd24) and
`tests/render/test_photon_beams.cpp` (96fa082e…a87a476) from the checkout against the
library's API (PLAN §2); neither is a gate input.
