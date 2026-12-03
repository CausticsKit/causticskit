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
| `bench_ab.py` | ABBA render-time medians |
| `measure_peak.py` | peak RSS |
| `relmse.py`, `vart.py` | paired-seed error and Var·t for the statistical gates (xpu, multi-GPU) |

sha256: `verify.py` d771caec…0e9e23, `verify_manifest.json` b5cd6200…aea4c,
`bench_ab.py` 472bb3e2…4ba8, `measure_peak.py` 626a7094…5f, `relmse.py` 37ff879b…16,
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

The manifest's t0 hashes and t1 bands predate the scene files at 230e2ac, so:

- t0 compares against the pre-migration build:
  `python3 scripts/verify.py t0 --vs <pre-migration build>/apps/sanders-render`.
- t1 is re-recorded on the pre-migration build before M2 gates on it:
  `python3 scripts/verify.py t1 --update --bin <pre-migration build>/apps/sanders-render`.

Binary paths given to `verify.py` and `bench_ab.py` must be absolute: they run the
renderer from a cache directory.

`bench_ab.py`'s default scenes do no photon mapping. Its ABBA gate runs them as they
are, and again with `--extra "--set options.surface_caustics true"`; the caustic
scenes below are timed by PLAN §9's paired-seed method.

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
`-dw -dp -v 0 --set options.device gpu`, compared by `iinfo --hash`. No script exists
yet. It lands before M2, whose commits must keep these hashes (PLAN §10.3; §0.3: the host and
device photon structs change together).

## Tests

M1 repairs `tests/render/test_photon_map.cpp` (sha256 5f5848c9…2fbd24) and
`tests/render/test_photon_beams.cpp` (96fa082e…a87a476) from the checkout against the
library's API (PLAN §2); neither is a gate input.
