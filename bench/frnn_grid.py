#!/usr/bin/env python3
"""FRNN's grid (github.com/lxxue/FRNN) beside csk_gpu_bench's Radius::knn(16) builds.

frnn_grid.py <out.json> finds every photon's 16 nearest others, at the smallest radius that finds
them all. The deposits follow photons.h's distributions, from another generator. Each time is wall
time from an idle device to an idle device, in google-benchmark's JSON."""
import json
import math
import sys
import time

import frnn
import torch

NP = 16


def deposits(dist, n):
    x = torch.rand(n, 3, device="cuda")
    if dist == "floor":
        x[:, 2] = 0
    focus = torch.arange(n, device="cuda") % 3 > 0  # two thirds
    x[focus, :2] = 0.5 + 0.05 * torch.randn(int(focus.sum()), 2, device="cuda")
    return x


def search(x, r):  # K counts the photon itself
    return frnn.frnn_grid_points(x[None], x[None], K=NP + 1, r=r)[0][0, :, -1]


def finds_all(d2):  # -1: fewer found
    return not bool((d2 < 0).any())


def widest(x):
    """The smallest radius within which every photon has its 16 others."""
    r = math.sqrt(NP / (math.pi * len(x)))
    while not finds_all(d2 := search(x, r)):
        r *= 1.25
    r = float(d2.max().sqrt()) * (1 + 1e-6)
    assert finds_all(search(x, r))
    return r


def times(f, reps=5, least=0.1):
    """Mean milliseconds of f in each of reps repetitions of at least `least` seconds."""
    out = []
    for _ in range(reps):
        torch.cuda.synchronize()
        start, runs = time.perf_counter(), 0
        while runs == 0 or time.perf_counter() - start < least:
            f()
            torch.cuda.synchronize()
            runs += 1
        out.append(1e3 * (time.perf_counter() - start) / runs)
    return out


torch.manual_seed(1)
rows = []
for dist in ("floor", "volume"):
    for n in (10_000, 100_000, 1_000_000):
        drawn = deposits(dist, n)
        for dim in (3, 2) if dist == "floor" else (3,):  # 2: told the plane, for a finer grid
            x = drawn[:, :dim].contiguous()
            r = widest(x)
            name = f"gpu/build/frnn{dim}d/knn/{dist}/n:{n}/manual_time"
            times(lambda: search(x, r), reps=1, least=0.2)  # warms up
            ms = times(lambda: search(x, r))
            print(name, " ".join(f"{t:.3g}" for t in ms), "ms", flush=True)
            rows += [{"name": name, "run_name": name, "run_type": "iteration", "real_time": t,
                      "time_unit": "ms"} for t in ms]
with open(sys.argv[1], "w") as f:
    json.dump({"context": {"torch": torch.__version__}, "benchmarks": rows}, f, indent=1)
