# mr-sanders migration gates (snapshot)

The scripts and inputs the M2 and M3 gates use (PLAN.md §10). mr-sanders git-ignores
`scripts/`, `tests/` and `scenes/`, so its commit does not pin them; these copies and
hashes are the versions the gates use. They are private to the migration: deleting
them later would leave them in history, so M8 publishes a history filtered of
`migration/` (`git filter-repo --invert-paths --path migration`).

Taken from mr-sanders at 230e2acd9eb4641835e9e07990481e8f2d140881 on 2026-12-02.
Copy `scripts/*` into the checkout's `scripts/` and run them from the checkout root:
`verify.py` and `bench_ab.py` find the tree from their own path, the others from the
current directory.

| Script | Gate |
|---|---|
| `verify.py`, `verify_manifest.json` | t0 bitwise battery (22 scenes) and t1 bands |
| `bench_ab.py` | ABBA render-time medians (M2 added the caustic preset and metrics) |
| `measure_peak.py` | peak RSS, polled (M2 gates on `peak.py`'s exact peak) |
| `relmse.py`, `vart.py` | paired-seed error and Var·t for the statistical gates (xpu, multi-GPU) |

sha256: `verify.py` d771caec…0e9e23, `verify_manifest.json` b5cd6200…aea4c,
`bench_ab.py` 837bd62b…0469 (M0 took 472bb3e2…4ba8), `measure_peak.py` 626a7094…5f, `relmse.py` 37ff879b…16,
`vart.py` fc61a15f…ee (`sha256sum scripts/*`).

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
| `VOL` | `~/Documents/pg-work/gprobe-runs/vol` (the AOV scene and frozen field) | `aov_arms.sh` |
| `DEPS`, `OSL` | the probe build's `_deps`, the OSL toolchain | `cfg.sh` |
| `GPUS` | the RTX 4070 Laptop's UUID (`aov_arms.sh` named the 3090's, now gone) | GPU renders |
| `CPUJ` | 4 | `r.sh`'s CPU threads |
| `WRAP` | none | a prefix for every render, e.g. a lock on a shared machine |

`cfg.sh SRC BUILD OPENPGL_SRC` configures a checkout offline. Where the checkout pins
OpenCaustics, it builds it from `OC_PIN` (default `~/Documents/oc-work/oc-pin`) only once
`pin.sh SRC` has checked that `OC_PIN` is a clean checkout of the full SHA its
`FetchContent_Declare(opencaustics ...)` gives as `GIT_TAG`, since a source dir bypasses
`GIT_TAG`. `build.sh BUILD` repeats the check on the cache's source dir before every
build, so an edited or moved pin cannot be built. Any other configure with
`-DFETCHCONTENT_SOURCE_DIR_OPENCAUSTICS` (the LTO preset, say) runs `pin.sh` first; its
line goes in the report.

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
| `~/blend-corpus/b7/classroom/classroom.sand` | 386b4bcc3da27653af6e7319a84a0df232b5cc81c51b027dba7ad2cd4eb35184 | `--set options.surface_caustics true` |

The three mr-sanders scenes in the bottom rows ship with photon caustics off. Classroom
is outside the mr-sanders tree; of its exports, `b7` is the unmodified one with caustic
settings (`exp/classroom_night` is a relit variant). It sets Cycles'
`caustics_reflective`/`caustics_refractive` but not the photon solver.

The pre-migration build runs with the FTZ/DAZ mode of the library's tasks (PLAN.md §5);
mr-sanders already sets it on every TBB worker (`FpEnvObserver`).

## GPU demo hashes

The 53 `scenes/demo_*.sand` listed with their sha256 in `demo_scenes.sha256`, rendered
on one GPU by the pre-migration and migrated builds at 320×240 and 8 spp with
`-dw -dp -v 0 --set options.device gpu`, compared by `iinfo --hash`.
`scripts/demo_hash.sh BIN OUT [LIST]`, run from the checkout root, checks the list, renders
them and writes `OUT/hashes.txt`; two runs compare by `diff`. M2's commits must keep these
hashes (PLAN §10.3; §0.3: the host and device photon structs change together).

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
| `~/blend-corpus/b7/classroom/classroom.sand` | 386b4bcc3da27653af6e7319a84a0df232b5cc81c51b027dba7ad2cd4eb35184 | 480×270, surface caustics |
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
records what it rendered, and removes the directory's old EXRs first, so a failed render
leaves none for `cmp.py` to pass.

The caustic AOV gate is the unguided arm only, 24 seeds of 7 files (168):
`aov_arms.sh BIN OUT gpu 8 25 48 U`.

## Tests

M1 repairs `tests/render/test_photon_map.cpp` (sha256 5f5848c9…2fbd24) and
`tests/render/test_photon_beams.cpp` (96fa082e…a87a476) from the checkout against the
library's API (PLAN §2); neither is a gate input.
