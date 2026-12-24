#!/usr/bin/env python3
"""The documentation's renders, from examples/path_tracer.cpp: render.py <build>/bin.
Needs numpy and Pillow."""
import pathlib
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

here = pathlib.Path(__file__).parent
exe = pathlib.Path(sys.argv[1]).resolve() / "example_path_tracer"


def render(passes, *mode):
    with tempfile.TemporaryDirectory() as d:
        subprocess.run([exe, str(passes), *mode], cwd=d, check=True)
        with open(next(pathlib.Path(d).glob("*.pfm")), "rb") as f:
            assert f.readline().strip() == b"PF"
            width, height = map(int, f.readline().split())
            assert float(f.readline()) < 0  # little-endian
            return np.frombuffer(f.read(), "<f4").reshape(height, width, 3)[::-1]


def save(name, rgb):
    srgb = np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * rgb.clip(0) ** (1 / 2.4) - 0.055)
    Image.fromarray((srgb.clip(0, 1) * 255 + 0.5).astype(np.uint8)).save(here / name, optimize=True)


# The caustic under the glass ball, darkened to show its shape and enlarged 4 times.
def caustic(rgb):
    return (0.25 * rgb[225:305, 260:380]).repeat(4, 0).repeat(4, 1)


# 200 path-traced samples take the 64 photon passes' time.
for name, image in ("photons", render(64)), ("alone", render(200, "pt")):
    save(f"path-tracer-{name}.png", image)
    save(f"caustic-{name}.png", caustic(image))
for passes in (1, 8, 512):
    save(f"caustic-{passes}.png", caustic(render(passes)))
