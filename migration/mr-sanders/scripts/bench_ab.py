#!/usr/bin/env python3
"""A/B benchmark harness for mr-sanders.

Runs N reps of each arm over a scene set, interleaved ABBA within one thermal
window, and reports per-scene medians and ratios.

  ./scripts/bench_ab.py --arm base=build/release/apps/sanders-render \
                        --arm il1=build/il1/apps/sanders-render \
                        --reps 3 --scenes teapot,mtlx,hair

Wall clock comes from the `bucket rendering` line of --verbosity 2, which is the
only number the measurement rules allow.
"""
import argparse
import os
import re
import statistics
import subprocess
import sys
import time

SCENES = {
    "pav":    ("scenes/blender/pavillon_barcelone_v1.2.sand", 16),
    "city":   ("scenes/city.sand", 8),
    "mtlx":   ("scenes/demo_mtlx_showcase.sand", 48),
    "teapot": ("scenes/teapot-full.sand", 16),
    "hair":   ("scenes/demo_hair.sand", 32),
    "vdb":    ("scenes/test_vdb_volume.sand", 2),
    "nmap":   ("scenes/test_normal_map.sand", 32),
    # variants used by individual experiments
    "hairlin": ("scenes/demo_hair_linear.sand", 32),
    # instance-level ladder: gsplat scenes have NO instancing, so they isolate
    # what a raised RTC_MAX_INSTANCE_LEVEL_COUNT costs a scene that never uses it
    "gsplat":  ("scenes/test_gaussian_splat.sand", 16),
    "gsrelit": ("scenes/demo_gsplat_relight.sand", 64),
    # many-lights benchmarks (city is an outlier - do not bench on it)
    "manylight": ("scenes/_manylight_gloss.sand", 64),
    "lightbox":  ("scenes/_lightbox.sand", 256),
    "pavcity":   ("scenes/_prod_pav_city.sand", 16),
    "fognoise":  ("scenes/demo_fog_noise.sand", 6),
    "procvol":   ("scenes/demo_procedural_volume.sand", 32),
    "atmthin":   ("scenes/_atm_thin.sand", 16),
    "atmdense":  ("scenes/_atm_dense.sand", 16),
    "pavstudio": ("scenes/_prod_pav_studio.sand", 16),
    "pavsoft":   ("scenes/_prod_pav_soft.sand", 16),
}
ORDER = ["pav", "city", "mtlx", "teapot", "hair", "nmap", "vdb"]

OUT = os.path.expanduser("~/.cache/sanders-bench")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

BUCKET_RE = re.compile(r"bucket rendering\s+(\d+):(\d+\.\d+)")
BUILD_RE = re.compile(r"node initialization done in\s+(\d+):(\d+\.\d+)")
PEAK_RE = re.compile(r"peak (?:RSS|memory)[^0-9]*([0-9.]+)\s*([KMG]B)", re.I)


def run_one(binary, scene, spp, tag, extra, keep_image, env_extra=()):
    path, _ = SCENES[scene]
    out = os.path.join(OUT, f"{tag}_{scene}.exr")
    cmd = [binary, os.path.join(ROOT, path), "-dw", "--verbosity", "2", "-s", str(spp), "-o", out] + extra
    env = dict(os.environ)
    for kv in env_extra:
        k, v = kv.split("=", 1)
        env[k] = v
    t0 = time.time()
    # cwd=OUT: scenes with cwd-relative aov paths would litter the repo root.
    os.makedirs(OUT, exist_ok=True)
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=OUT)
    wall = time.time() - t0
    text = p.stdout + p.stderr
    m = BUCKET_RE.search(text)
    if not m:
        sys.stderr.write(f"!! no bucket line for {tag}/{scene}\n{text[-2000:]}\n")
        return None, None, wall, None
    secs = int(m.group(1)) * 60 + float(m.group(2))
    peak = None
    mp = re.findall(r"^\d\d:\d\d:\d\d\s+(\d+)MB", text, re.M)
    if mp:
        peak = max(int(x) for x in mp)
    mb = BUILD_RE.search(text)
    build = (int(mb.group(1)) * 60 + float(mb.group(2))) if mb else None
    if not keep_image and os.path.exists(out):
        os.remove(out)
    return secs, peak, wall, build


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True,
                    help="name=path/to/binary[:extra args]")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--scenes", default=",".join(ORDER))
    ap.add_argument("--spp", default="", help="scene=spp,scene=spp overrides")
    ap.add_argument("--extra", default="", help="extra args for every arm")
    ap.add_argument("--keep", action="store_true", help="keep output EXRs")
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)

    arms = []
    for a in args.arm:
        # NAME=path@@ENV=V,ENV=V  -> per-arm environment
        env_extra = []
        if "@@" in a:
            a, _, envs = a.partition("@@")
            env_extra = [e for e in envs.split(",") if e]
        name, rest = a.split("=", 1)
        if "::" in rest:
            binary, extra = rest.split("::", 1)
            extra = extra.split()
        else:
            binary, extra = rest, []
        extra += args.extra.split()
        arms.append((name, binary, extra, env_extra))

    spp_over = {}
    for kv in args.spp.split(","):
        if "=" in kv:
            k, v = kv.split("=")
            spp_over[k] = int(v)

    scenes = [s for s in args.scenes.split(",") if s]
    results = {(a[0], s): [] for a in arms for s in scenes}
    peaks = {(a[0], s): [] for a in arms for s in scenes}
    builds = {(a[0], s): [] for a in arms for s in scenes}

    # rep -1 is a throw-away warm-up: the first pass over a cold machine runs
    # 15-20% faster than steady state and would otherwise skew every median.
    for rep in range(-1, args.reps):
        # rotate arm order every rep (ABBA...) so drift cannot favour one arm
        order = arms if rep % 2 == 0 else list(reversed(arms))
        for scene in scenes:
            spp = spp_over.get(scene, SCENES[scene][1])
            for name, binary, extra, env_extra in order:
                secs, peak, wall, build = run_one(binary, scene, spp, name, extra, args.keep, env_extra)
                if secs is None:
                    continue
                if rep < 0:
                    print(f"  warmup  {scene:7s} {name:12s} {secs:8.3f}s", flush=True)
                    continue
                results[(name, scene)].append(secs)
                if peak:
                    peaks[(name, scene)].append(peak)
                if build is not None:
                    builds[(name, scene)].append(build)
                print(f"  rep{rep} {scene:7s} {name:12s} {secs:8.3f}s "
                      f"(wall {wall:6.2f}s, peak {peak}MB)", flush=True)

    base = arms[0][0]
    print()
    hdr = f"{'scene':8s}" + "".join(f"{a[0]:>14s}" for a in arms)
    if len(arms) > 1:
        hdr += "".join(f"{a[0]+'/'+base:>16s}" for a in arms[1:])
    print(hdr)
    for scene in scenes:
        row = f"{scene:8s}"
        meds = {}
        for name, *_ in arms:
            v = results[(name, scene)]
            if not v:
                row += f"{'--':>14s}"
                continue
            meds[name] = statistics.median(v)
            row += f"{meds[name]:>13.3f}s"
        for name, *_ in arms[1:]:
            if name in meds and base in meds:
                row += f"{meds[name]/meds[base]:>15.4f}x"
        print(row)
    print()
    for scene in scenes:
        for name, *_ in arms:
            v = results[(name, scene)]
            pk = peaks[(name, scene)]
            if v:
                spread = (max(v) - min(v)) / statistics.median(v) * 100
                bd = builds[(name, scene)]
                print(f"  {scene:7s} {name:12s} n={len(v)} med={statistics.median(v):7.3f} "
                      f"spread={spread:5.1f}%  raw={['%.2f' % x for x in v]} "
                      f"peakRSS={max(pk) if pk else '?'}MB "
                      f"build={statistics.median(bd) if bd else '?'}s")


if __name__ == "__main__":
    main()
