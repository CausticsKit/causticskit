# Benchmarks

These programs measure what [Performance](../docs/performance.md) reports. `csk_bench` times the
library on the CPU, and `csk_gpu_bench` on an NVIDIA GPU. Each times the library beside the
structure that a renderer would otherwise use.

```sh
cmake -S . -B build-bench -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCAUSTICSKIT_BUILD_BENCHMARKS=ON -DCAUSTICSKIT_BUILD_TESTS=OFF
cmake --build build-bench
build-bench/bin/csk_bench --benchmark_list_tests
build-bench/bin/csk_bench --benchmark_filter='^gather/.*/floor/n:1000000/'
```

Add `-DCAUSTICSKIT_ENABLE_GPU=ON` for `csk_gpu_bench`, which needs a GPU that runs OptiX. The
build uses an installed google-benchmark (1.8 or later) and nanoflann (2.1.1 or later), or
fetches them. It always fetches cuBQL, at a pinned commit.

## Reading the output

A line of the output, shortened:

```
gpu/gather/knn_clipped/volume/n:1000000/found:16   4.07 ms   cubql=5.03 timed=4.52 found=1.30
```

**Time** is the library's. Each rival's time is in a column of its own, in milliseconds. Here the
library took 4.07 ms and cuBQL 5.03 ms. `found:16` in the name sets the radius, at which a lookup
finds 16 photons on average. The column `found` is the number that it did find, here with a
smaller radius.

The library and its rivals take turns, one run each, until the benchmark ends, so they all run
at the same clock speed.

Before a rival is timed, its results are compared with the library's on the same data. A benchmark
whose results differ stops with an error. Two rivals may differ slightly. cuBQL may in one lookup of
100 000, because it rounds its boxes, and Embree may miss 0.5% of the beams, because it skips
curves close to a ray's origin.

## What is timed

A lookup benchmark times a whole frame: one lookup for each pixel of a 1920 × 1080 image, on
every thread that the process may use. The pixels are taken as a renderer takes them. On the CPU
a task is a tile of 32 × 32 pixels, and on the GPU a warp is a tile of 8 × 4. Every lookup adds
up the flux it finds.

A build benchmark times a build alone, from photons that are already stored to a structure that
is ready for lookups. On the GPU, a time runs from an idle device to an idle device, with the
photons in device memory.

`<data>` is `floor` or `volume` ([The data](#the-data)). In the names below:

- **`global`** has one radius for all photons. It is the one at which a pixel finds `found` photons.
- **`knn`** has a radius for each photon, from `Radius::knn(16)`.
- **`knn_clipped`** has those radii, and each lookup clips them to half of `global`'s radius. A
  hybrid renderer clips them in this way, to the size of a pixel.

The column **`timed`** is the library with motion blur, where each photon and each pixel has a
time. Only maps with a radius for each photon take times, so `global` has no such column.

### On the CPU

| Name | Measures | Other columns |
|---|---|---|
| `store` | Storing N photons from every thread | |
| `build/<global\|knn>/<data>` | A build. `bytes` is the map's memory for each photon. | `nanoflann`, `timed` |
| `gather/<global\|knn\|knn_clipped>/<data>` | The photons within reach of each pixel | `nanoflann` for `global`, `timed` for `knn` |
| `nearest/global/<data>` | The `found` nearest photons | `nanoflann` |
| `pick/knn/<data>` | One photon for each pixel, chosen by its contribution | |
| `rays/knn/volume` | The photons along each camera ray through fog | `timed` |
| `sppm/<build\|lookup>/<iteration>` | One SPPM iteration, in the library's visible points style | `photon_storing`, the library's other style, and `grid`, pbrt-v4's |
| `beams/<build\|rays>` | Photon beams: a build, and the beams that each camera ray meets | `embree` |
| `guide/<build\|update\|sample\|credit>` | The emission guide: its build, its update after a pass, and a million samples or credits | |

### On the GPU

| Name | Measures | Other columns |
|---|---|---|
| `gpu/store` | Storing N photons and compacting them | |
| `gpu/build/<global\|knn>/<data>` | A build | `cubql`, and `rt` for a map on the ray tracing cores (`IAS`) |
| `gpu/build/timed/<data>` | A build with motion blur, with `knn`'s radii | `still`, the same photons without times |
| `gpu/gather/<global\|knn\|knn_clipped>/<data>` | The photons within reach of each pixel, in the caller's own kernel | `cubql`, `timed` |
| `gpu/rays/knn/volume` | The photons along each camera ray through fog | `cubql`, `timed` |
| `gpu/<pick\|find\|find_rays>/<global\|knn>/<data>` | The batched calls `map.pick` and `map.find_pairs`, by the tree walk | `rt` (`IAS`) and `rt_gas` (`GAS`) |
| `gpu/cpu_build/knn/<data>` | A build on the CPU | `knn_device`, where the GPU finds the radii |
| `gpu/beams/<build\|find>` | Photon beams by the tree walk: a build, and the pairs of a camera ray and a beam that it meets | `rt` and `rt_gas` |

## The data

**`floor`** has photons on a unit square, as a caustic on a floor. Two thirds of them fall in a
Gaussian focus and a third is spread evenly. **`volume`** has them in the unit cube, and the focus
is a shaft of light along the camera's rays. The camera looks straight at the square or the
cube. In `volume`, a pixel's lookup is at a random depth.

**Beams** are the flights of photons through fog that fills the unit cube. Every second one comes
from a spot light and the others are scattered. Their radius is the one at which a camera ray
meets 32 of them on average.

**An SPPM iteration** is either `synthetic` or read from a file. The synthetic one has a visible
point for each pixel of the floor and a million photons, every second of which lands where no
visible point lies. `CSK_BENCH_SPPM_DIR=<dir>` adds one iteration for each `<name>.vp` in `<dir>`.
That file holds the visible points as float32 (x, y, z, radius), and `<name>.ph` beside it holds
the photons as (x, y, z). The grid also needs `CSK_BENCH_SPPM_PIXELS=<n>`, the number of pixels of
the film. The [pbrt-v4 fork](https://github.com/CausticsKit/pbrt-v4)'s profiling build writes such
files when `SPPM_DUMP` is set, as its `CAUSTICSKIT.md` describes.

## The baselines

**[nanoflann](https://github.com/jlblancoc/nanoflann)** is a header-only kd-tree. It runs with its
default settings and builds on as many threads as the library. The photons are then put in its
tree's order, which makes its lookups faster and which the library does too. For a `knn` build it
also finds every photon's radius, on all threads.

**The grid** is the hashed grid of visible points in pbrt-v4's SPPM integrator (*Physically Based
Rendering*, third edition, sections 16.2.5 and 16.2.6). It is written from pbrt's behaviour and
contains none of its code ([`baselines.h`](baselines.h)). It is compared with the library's
visible points style.

**[Embree](https://github.com/RenderKit/embree)** holds each beam as a flat linear curve, with
which renderers draw hair. A filter collects every beam that a ray meets.

**[cuBQL](https://github.com/NVIDIA/cuBQL)** builds a bounding volume hierarchy. It is built by
its fastest builder, which sorts 64-bit Morton codes, with leaves of 24 photons, the best of the
sizes that we tried. Its default builder took 1.5 to 3.5 times as long, for lookups that took 0.98
of the time. The photons have the library's layout, 16 bytes for a position and a radius with the
flux beside them, and are put in the tree's order. For `knn`, the tree is refitted to the photons'
balls. For `knn_clipped` it keeps their positions, which was faster, and searches the clipped
radius. The library and cuBQL both allocate from CUDA's memory pool.

**[FRNN](https://github.com/lxxue/FRNN)** finds nearest neighbours through a uniform grid, from
PyTorch. `python bench/frnn_grid.py <out.json>` times it on the search for every photon's 16
nearest others, which is a part of the library's `Radius::knn(16)` build. It gets the smallest
radius that finds them all. `frnn2d` is told that the photons lie in a plane, which makes its grid
finer. The script needs an installed FRNN. The published times are of commit `efc6b37`, on PyTorch
2.16.0 and CUDA 13.5, which needs `-std=c++20` in FRNN's `setup.py`.

## Measuring

Close other programs and use mains power. A processor with fast and slow cores gives steadier
times on the fast ones alone. The published CPU times are from the 12 threads of the performance
cores of a Core i7-13700H:

```sh
taskset -c 0-11 build-bench/bin/csk_bench --benchmark_repetitions=5 \
    --benchmark_report_aggregates_only=true --benchmark_out=cpu.json
```

`csk_gpu_bench` ran on the same 12 threads, which its `gpu/cpu_build` times depend on.

Compare a change of the library through the ratio of its time to a rival's, which does not depend
on the clock. Two builds of the same code can still differ by a few percent on the CPU, because
code moves in memory [Mytkowicz et al. 2009, "Producing Wrong Data Without Doing Anything
Obviously Wrong!", ASPLOS].
