#!/usr/bin/env python3
"""relMSE + Var*t for mr-sanders, against a converged reference.

Raw variance is dominated by the brightest pixels, so a change that only touches
the dim majority reads as a wash. relMSE (Rousselle et al. 2011) is the metric
the MIS-compensation paper reports and the one that survives a firefly.

The reference is the mean of one high-spp render per arm, each on its own seed,
so neither arm shares a noise realisation with it. Their disagreement is printed
as `ref spread` -- if that is not far below the measured relMSE, raise --ref-spp.

  ./scripts/relmse.py --scene scenes/_misc_diffuse.sand --spp 16 \
      --config "base:SANDERS_MISCOMP=0" --config "comp:SANDERS_MISCOMP=1"
"""
import argparse
import os
import re
import statistics
import subprocess
import sys

import numpy as np
import OpenImageIO as oiio

BUCKET_RE = re.compile(r"bucket rendering\s+(\d+):(\d+\.\d+)")
OUT = os.path.expanduser("~/.cache/sanders-relmse")


def render(binary, scene, spp, res, seed, out, env_extra, extra_args):
    env = dict(os.environ)
    for kv in env_extra:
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


def rel_mse(img, ref):
    return float((((img - ref) ** 2) / (ref ** 2 + 1e-2)).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", default="build/release-avx2/apps/sanders-render")
    ap.add_argument("--scene", required=True)
    ap.add_argument("--spp", type=int, default=16)
    ap.add_argument("--ref-spp", type=int, default=4096)
    ap.add_argument("-r", nargs=2, type=int, default=None)
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--config", action="append", required=True,
                    help="NAME:ENV=V,ENV=V  (env list may be empty)")
    ap.add_argument("--extra", default="")
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    tag = os.path.basename(args.scene).replace(".sand", "")
    extra = args.extra.split()
    configs = [(n, [e for e in envs.split(",") if e])
               for n, _, envs in (c.partition(":") for c in args.config)]

    refs = []
    for i, (name, env) in enumerate(configs):
        path = os.path.join(OUT, f"{tag}_ref_{name}.exr")
        if not os.path.exists(path):
            render(args.binary, args.scene, args.ref_spp, args.r,
                   900 + i, path, env, extra)
        refs.append(read_rgb(path))
    ref = np.mean(refs, axis=0)
    spread = max(rel_mse(r, ref) for r in refs)
    print(f"  ref spread {spread:.3e}")

    times = {n: [] for n, _ in configs}
    errs = {n: [] for n, _ in configs}
    imgs = {n: [] for n, _ in configs}
    for seed in range(args.seeds):
        # Interleave so thermal drift hits both arms alike.
        for name, env in (configs if seed % 2 == 0 else configs[::-1]):
            path = os.path.join(OUT, f"{tag}_{name}_{seed}.exr")
            times[name].append(render(args.binary, args.scene, args.spp, args.r,
                                      seed, path, env, extra))
            img = read_rgb(path)
            imgs[name].append(img)
            errs[name].append(rel_mse(img, ref))

    print()
    base = None
    for name, _ in configs:
        e = statistics.mean(errs[name])
        t = statistics.median(times[name])
        var = float(np.stack(imgs[name]).var(axis=0, ddof=1).mean())
        if base is None:
            base = (e, e * t)
        print(f"  {name:6s} relMSE={e:.4e} ({base[0]/e:5.2f}x)  t={t:6.3f}s  "
              f"relMSE*t={e*t:.4e} ({base[1]/(e*t):5.2f}x)  var={var:.3e}  "
              f"mean={float(np.stack(imgs[name]).mean()):.6f}")


if __name__ == "__main__":
    main()
