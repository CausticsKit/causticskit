#!/usr/bin/env python3
"""The chart of docs/performance.md, drawn from that page's own table: plot.py. Needs matplotlib."""
import pathlib
import re

import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

INK, MUTED, GRID, BAR = "#191919", "#666666", "#e6e6e6", "#257de0"
plt.rcParams.update({
    "svg.fonttype": "none", "svg.hashsalt": "causticskit", "font.size": 9.5,
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
})

here = pathlib.Path(__file__).parent
rows = re.findall(r"^\| (.+?) \| (.+?) \| ([\d.]+) to ([\d.]+)× \|$",
                  (here.parent / "performance.md").read_text(), re.M)

fig, ax = plt.subplots(figsize=(8.75, 0.29 * len(rows) + 0.7), layout="constrained")
for y, (_, _, low, high) in enumerate(rows):
    ax.plot([float(low), float(high)], [y, y], color=BAR, linewidth=7, solid_capstyle="butt")
    ax.annotate(f"{high}×", (float(high), y), (9, 0), textcoords="offset points", va="center",
                color=MUTED)
ax.axvline(1, color=MUTED, linewidth=1.5, linestyle=(0, (4, 2.7)), zorder=1)
ax.set(xscale="log", xlim=(1 / 16, 40), ylim=(len(rows) - 0.4, -0.6))
ax.set_yticks(range(len(rows)), [f"{work.replace('`', '')}, against {other}"
                                 for work, other, _, _ in rows], color=INK)
ax.xaxis.set_major_locator(FixedLocator([1 / 16, 1 / 4, 1, 4, 16]))
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}×" if v >= 1 else f"1/{1 / v:g}×"))
ax.xaxis.set_minor_locator(NullLocator())
ax.set_xlabel("Speed-up. Right of the dashed line, the library is faster.", color=MUTED)
ax.tick_params(length=0, colors=MUTED, axis="x")
ax.tick_params(length=0, axis="y")
ax.grid(axis="x", color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
ax.spines[:].set_visible(False)
fig.savefig(here / "performance.svg", metadata={"Date": None})
