#!/usr/bin/env python3
"""Reference-free Var*t for mr-sanders.

Variance is estimated from K independent-seed replicas (per-pixel sample
variance across replicas, averaged over pixels and channels), so comparing two
configs never inherits bias from a shared reference. Multiplied by the median
render time, that is the efficiency metric a sampling change has to beat.

  ./scripts/vart.py --scene scenes/test_vdb_volume.sand --spp 8 -r 320 240 \
      --config "sobol:" --config "cheap:SANDERS_VOL_QMC_STEPS=0"
"""
import argparse
import os
import re
import statistics
import subprocess
import sys
import time

import numpy as np
import OpenImageIO as oiio

BUCKET_RE = re.compile(r"bucket rendering\s+(\d+):(\d+\.\d+)")
OUT = os.path.expanduser("~/.cache/sanders-bench")


def render(binary, scene, spp, res, seed, out, env_extra, extra_args):
    env = dict(os.environ)
    for kv in env_extra:
        if kv:
            k, v = kv.split("=", 1)
            env[k] = v
    cmd = [binary, scene, "-dw", "--verbosity", "2", "-s", str(spp),
           "--set", "options.seed", str(seed), "-o", out]
    if res:
        cmd += ["-r", str(res[0]), str(res[1])]
    cmd += extra_args
    p = subprocess.run(cmd, capture_output=True, text=True, env=env)
    m = BUCKET_RE.search(p.stdout + p.stderr)
    if not m:
        sys.stderr.write((p.stdout + p.stderr)[-1500:])
        raise SystemExit(f"no timing for {out}")
    return int(m.group(1)) * 60 + float(m.group(2))


def read_rgb(path):
    inp = oiio.ImageInput.open(path)
    if inp is None:
        raise SystemExit(f"cannot read {path}")
    spec = inp.spec()
    pix = inp.read_image(0, 0, 0, min(3, spec.nchannels), "float")
    inp.close()
    return np.array(pix).reshape(spec.height, spec.width, -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", default="build/release/apps/sanders-render")
    ap.add_argument("--scene", required=True)
    ap.add_argument("--spp", type=int, default=8)
    ap.add_argument("-r", nargs=2, type=int, default=None)
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--reps", type=int, default=1, help="timing reps per seed")
    ap.add_argument("--config", action="append", required=True,
                    help="NAME:ENV=V,ENV=V  (env list may be empty)")
    ap.add_argument("--extra", default="")
    ap.add_argument("--tag", default="vt")
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    configs = []
    for c in args.config:
        name, _, envs = c.partition(":")
        configs.append((name, [e for e in envs.split(",") if e]))

    results = {}
    # Interleave configs per seed so thermal drift hits both arms alike.
    times = {n: [] for n, _ in configs}
    for seed in range(args.seeds):
        order = configs if seed % 2 == 0 else list(reversed(configs))
        for name, env in order:
            out = os.path.join(OUT, f"{args.tag}_{name}_{seed}.exr")
            for rep in range(args.reps):
                t = render(args.binary, args.scene, args.spp, args.r, seed, out,
                           env, args.extra.split())
                times[name].append(t)
            print(f"  seed{seed} {name:10s} {t:7.3f}s", flush=True)

    print()
    base = None
    for name, _ in configs:
        imgs = [read_rgb(os.path.join(OUT, f"{args.tag}_{name}_{s}.exr"))
                for s in range(args.seeds)]
        stack = np.stack(imgs, axis=0)
        # per-pixel, per-channel sample variance across replicas
        var = stack.var(axis=0, ddof=1)
        mean_var = float(var.mean())
        t = statistics.median(times[name])
        vart = mean_var * t
        mean_val = float(stack.mean())
        if base is None:
            base = (mean_var, t, vart)
        print(f"  {name:10s} var={mean_var:.6e}  t={t:7.3f}s  Var*t={vart:.6e}  "
              f"({base[2]/vart:6.3f}x vs {configs[0][0]})  mean={mean_val:.6f}")
        results[name] = (mean_var, t, vart, mean_val)

    # A sampling change must not move the converged mean; flag it if it does.
    names = [n for n, _ in configs]
    if len(names) > 1:
        m0 = results[names[0]][3]
        for n in names[1:]:
            d = (results[n][3] - m0) / m0 * 100.0 if m0 else 0.0
            print(f"  mean shift {n} vs {names[0]}: {d:+.4f}%")


if __name__ == "__main__":
    main()
