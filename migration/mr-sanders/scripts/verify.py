#!/usr/bin/env python3
"""T0 / T1 / furnace verification harness for the vectorized-wavefront program.

t0       Bit-exact battery: render each scene, compare pixel SHA-1 (`iinfo
         --hash`; never file md5 - EXR carries a DateTime header) against
         verify_manifest.json, or against a second binary with --vs.
t1       Statistical equivalence: K independent-seed replicas at fixed spp;
         MAE vs a converged reference rendered with the depth-first scheduler
         and a disjoint seed (method- AND seed-independent). Pass while the
         replica-mean MAE stays inside the stored band; a vectorized change
         must not move the estimator either way.
furnace  Closed-BSDF / energy-conservation scenes: the converged image must
         equal the environment radiance. Absolute physics bound, never
         updated from a render.

  ./scripts/verify.py t0 [--update] [--vs BIN] [--scenes a,b]
  ./scripts/verify.py t1 [--update] [--scenes a,b]
  ./scripts/verify.py furnace [--scenes a,b]

Manifest (scripts/verify_manifest.json) stores hashes + numbers only, plus
each scene file's SHA-1 so an edited scene invalidates its stored values.
References live in ~/.cache/sanders-verify/. Exits non-zero on any FAIL.
"""
import argparse
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys

import numpy as np
import OpenImageIO as oiio

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST = os.path.join(ROOT, "scripts", "verify_manifest.json")
CACHE = os.path.expanduser("~/.cache/sanders-verify")
DEFAULT_BIN = os.path.join(ROOT, "build", "apps", "sanders-render")

# scene -> (path, spp). All T0 renders are 320x240.
T0_SCENES = {
    "pav":       ("scenes/blender/pavillon_barcelone_v1.2.sand", 4),
    "city":      ("scenes/city_small.sand", 4),
    "teapot":    ("scenes/teapot-full.sand", 8),
    "mtlx":      ("scenes/demo_mtlx_showcase.sand", 8),
    "openpbr":   ("scenes/test_openpbr.sand", 8),
    "hair":      ("scenes/demo_hair.sand", 8),
    "hairbsdf":  ("scenes/demo_hair_modes.sand", 8),
    "sss":       ("scenes/test_sss.sand", 8),
    "vdb":       ("scenes/test_vdb_volume.sand", 4),
    "volemit":   ("scenes/demo_volume_emission.sand", 4),
    "fog":       ("scenes/demo_fog_sphere.sand", 4),
    "atmo":      ("scenes/demo_atmosphere.sand", 4),
    "nested":    ("scenes/demo_nested_dielectrics.sand", 8),
    "caustic":   ("scenes/water-caustic.sand", 4),
    "gsplat":    ("scenes/test_gaussian_splat.sand", 8),
    "gsrelight": ("scenes/demo_gsplat_relight.sand", 8),
    "mbcam":     ("scenes/test_motion_blur_camera.sand", 8),
    "mbobj":     ("scenes/test_motion_blur_objects.sand", 8),
    "subdiv":    ("scenes/demo_subdivision.sand", 8),
    "instance":  ("scenes/demo_multi_level_instancing.sand", 8),
    "adaptive":  ("scenes/demo_adaptive_sampling.sand", 16),
    "aovs":      ("scenes/demo_aovs.sand", 4),
}
T0_RES = (320, 240)

# scene -> (path, spp, K replicas, W, H, ref_spp). Production-class scenes:
# the estimator-diverse set the speedup demo runs on.
T1_SCENES = {
    "pav":     ("scenes/blender/pavillon_barcelone_v1.2.sand", 16, 6, 480, 270, 1024),
    # city is an outlier (weird RIS behaviour) - determinism-only, never T1.
    "manylight": ("scenes/_manylight_gloss.sand", 16, 6, 480, 270, 1024),
    "hair":    ("scenes/demo_hair.sand", 16, 6, 480, 270, 1024),
    "vdb":     ("scenes/test_vdb_volume.sand", 16, 6, 480, 270, 1024),
    "caustic": ("scenes/water-caustic.sand", 16, 6, 480, 270, 1024),
}
T1_REF_SEED = 1000   # replicas use seeds 1..K; disjoint by construction

# scene -> (path, spp, want, bias_tol, p999_max, xfail-reason or None).
# Bias = |image mean - want|: the quantity a furnace actually tests; p99.9
# bounds the tail without flapping on fireflies. At suite creation (512 spp)
# the OpenPBR closure carries a real ~0.5% whole-image residual from grazing
# pixels (the old repro only checked a centre window), so 0.008 is the
# "no worse than today" line.
FURNACE_SCENES = {
    "openpbr_white": ("tests/scenes/furnace/furnace_openpbr_white.sand", 512,
                      1.0, 0.008, 1.05, None),
    "openpbr_stack": ("tests/scenes/furnace/furnace_openpbr_stack.sand", 512,
                      1.0, 0.008, 1.12, None),
    # The two volume furnaces differ only in which shadow-transmittance
    # estimator medium_transmittance() picks: uniform sigma_t takes the closed
    # form, a soft edge takes ratio tracking. Keep both - the Aug 17 2026 MIS
    # bug was invisible in the heterogeneous one.
    "volume":        ("tests/scenes/furnace/furnace_volume.sand", 512,
                      1.0, 0.008, 1.10, None),
    "volume_het":    ("tests/scenes/furnace/furnace_volume_het.sand", 512,
                      1.0, 0.008, 1.10, None),
}

BUCKET_RE = re.compile(r"bucket rendering\s+(\d+):(\d+\.\d+)")


def sha1_file(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pixel_hash(exr):
    out = subprocess.run(["iinfo", "--hash", exr], capture_output=True,
                         text=True, check=True).stdout
    m = re.search(r"SHA-1:\s*([0-9A-Fa-f]+)", out)
    if not m:
        sys.exit(f"no SHA-1 from iinfo for {exr}")
    return m.group(1)


def render(binary, scene, out, spp, res=None, sets=(), timeout=7200):
    cmd = [binary, os.path.join(ROOT, scene), "-dw", "-dp", "-v", "0",
           "-s", str(spp), "-o", out]
    if res:
        cmd += ["-r", str(res[0]), str(res[1])]
    for k, v in sets:
        cmd += ["--set", k, str(v)]
    if os.path.exists(out):
        os.remove(out)
    # cwd=CACHE: scenes with cwd-relative outputs (AOV specs, imager dumps)
    # must not litter the repo root.
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                       cwd=CACHE)
    if not os.path.exists(out):  # never trust exit code alone
        sys.exit(f"render produced no output: {' '.join(cmd)}\n{p.stderr[-2000:]}")
    return out


def read_rgb(exr):
    i = oiio.ImageInput.open(exr)
    if i is None:
        sys.exit(f"cannot open {exr}")
    s = i.spec()
    a = np.asarray(i.read_image(format="float"), dtype=np.float64)
    i.close()
    return a.reshape(s.height, s.width, s.nchannels)[..., :3]


def load_manifest():
    if os.path.exists(MANIFEST):
        with open(MANIFEST) as f:
            return json.load(f)
    return {}


def save_manifest(m):
    with open(MANIFEST, "w") as f:
        json.dump(m, f, indent=2, sort_keys=True)
        f.write("\n")


def scene_stale(entry, scene_path):
    return entry.get("scene_sha1") != sha1_file(os.path.join(ROOT, scene_path))


def run_t0(args, manifest):
    os.makedirs(CACHE, exist_ok=True)
    names = args.scenes.split(",") if args.scenes else list(T0_SCENES)
    section = manifest.setdefault("t0", {})
    failed = []
    for name in names:
        path, spp = T0_SCENES[name]
        out = os.path.join(CACHE, f"t0_{name}.exr")
        h = pixel_hash(render(args.bin, path, out, spp, T0_RES))
        if args.vs:
            out_b = os.path.join(CACHE, f"t0_{name}_vs.exr")
            h_b = pixel_hash(render(args.vs, path, out_b, spp, T0_RES))
            ok = h == h_b
            print(f"  t0 {name:<10s} {'OK' if ok else 'MISMATCH'}  {h[:12]} vs {h_b[:12]}")
        elif args.update or name not in section:
            section[name] = {"scene_sha1": sha1_file(os.path.join(ROOT, path)),
                             "hash": h, "spp": spp, "res": list(T0_RES)}
            print(f"  t0 {name:<10s} RECORDED {h[:12]}")
            continue
        else:
            e = section[name]
            if scene_stale(e, path):
                print(f"  t0 {name:<10s} STALE (scene file changed; --update)")
                failed.append(name)
                continue
            ok = e["hash"] == h
            print(f"  t0 {name:<10s} {'OK' if ok else 'MISMATCH'}  {h[:12]}"
                  + ("" if ok else f" want {e['hash'][:12]}"))
        if not ok:
            failed.append(name)
    return failed


def mae(img, ref):
    return float(np.abs(img - ref).mean())


def run_t1(args, manifest):
    os.makedirs(CACHE, exist_ok=True)
    names = args.scenes.split(",") if args.scenes else list(T1_SCENES)
    section = manifest.setdefault("t1", {})
    failed = []
    for name in names:
        path, spp, k, w, h_, ref_spp = T1_SCENES[name]
        scene_sha = sha1_file(os.path.join(ROOT, path))
        ref_exr = os.path.join(CACHE, f"t1_ref_{name}_{scene_sha[:12]}_{ref_spp}.exr")
        if not os.path.exists(ref_exr):
            print(f"  t1 {name:<8s} rendering depth-first reference ({ref_spp} spp)...")
            render(args.bin, path, ref_exr, ref_spp, (w, h_),
                   sets=[("options.scheduler", "depthfirst"),
                         ("options.seed", T1_REF_SEED)])
        ref = read_rgb(ref_exr)

        maes = []
        for seed in range(1, k + 1):
            out = os.path.join(CACHE, f"t1_{name}_{seed}.exr")
            render(args.bin, path, out, spp, (w, h_),
                   sets=[("options.seed", seed)])
            maes.append(mae(read_rgb(out), ref))
        mean = statistics.mean(maes)
        sem = statistics.stdev(maes) / (k ** 0.5)

        if args.update or name not in section:
            section[name] = {"scene_sha1": scene_sha, "mae_mean": mean,
                             "mae_sem": sem, "spp": spp, "K": k,
                             "res": [w, h_], "ref_spp": ref_spp}
            print(f"  t1 {name:<8s} RECORDED mae {mean:.3e} +- {sem:.1e}")
            continue

        e = section[name]
        if scene_stale(e, path):
            print(f"  t1 {name:<8s} STALE (scene file changed; --update)")
            failed.append(name)
            continue
        # 5-sigma band on the recorded run, floored at 2% relative: catches an
        # estimator shift in either direction without tripping on noise.
        band = max(5.0 * e["mae_sem"], 0.02 * e["mae_mean"])
        ok = abs(mean - e["mae_mean"]) <= band
        print(f"  t1 {name:<8s} {'OK' if ok else 'FAIL'}  mae {mean:.3e} "
              f"(stored {e['mae_mean']:.3e} +- {band:.1e})")
        if not ok:
            failed.append(name)
    return failed


def run_furnace(args, _manifest):
    os.makedirs(CACHE, exist_ok=True)
    names = args.scenes.split(",") if args.scenes else list(FURNACE_SCENES)
    failed = []
    for name in names:
        path, spp, want, bias_tol, p999_max, xfail = FURNACE_SCENES[name]
        out = os.path.join(CACHE, f"furnace_{name}.exr")
        lum = read_rgb(render(args.bin, path, out, spp)) @ [0.2126, 0.7152, 0.0722]
        bias = float(lum.mean() - want)
        p999 = float(np.percentile(lum, 99.9))
        ok = abs(bias) <= bias_tol and p999 <= p999_max
        if xfail:
            tag = "XPASS (bug fixed? drop the xfail)" if ok else "XFAIL"
            print(f"  furnace {name:<14s} {tag}  bias {bias:+.4f} "
                  f"p99.9 {p999:.4f}\n    {xfail}")
            continue
        print(f"  furnace {name:<14s} {'OK' if ok else 'ENERGY FAIL'}  "
              f"bias {bias:+.4f} (tol {bias_tol}) "
              f"p99.9 {p999:.4f} (max {p999_max})")
        if not ok:
            failed.append(name)
    return failed


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["t0", "t1", "furnace", "all"])
    ap.add_argument("--bin", default=DEFAULT_BIN)
    ap.add_argument("--vs", help="t0: compare against this binary instead of the manifest")
    ap.add_argument("--update", action="store_true",
                    help="record current results as the new baseline (t0/t1)")
    ap.add_argument("--scenes", help="comma-separated subset")
    args = ap.parse_args()

    manifest = load_manifest()
    modes = ["t0", "t1", "furnace"] if args.mode == "all" else [args.mode]
    failed = []
    for m in modes:
        print(f"[{m}]")
        failed += {"t0": run_t0, "t1": run_t1, "furnace": run_furnace}[m](args, manifest)
    if args.update:
        save_manifest(manifest)
    if failed:
        print(f"FAILED: {', '.join(failed)}")
        sys.exit(1)
    print("all green")


if __name__ == "__main__":
    main()
