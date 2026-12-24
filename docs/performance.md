# Performance

This page tells you what the library will cost in your renderer, how it compares with other
libraries, and which options are fast. All times come from one laptop, with a Core i7-13700H
processor and a GeForce RTX 4070 Laptop GPU.

## What to expect

These are the times for one pass with a million photons and an image of 1920 × 1080 pixels. The
CPU times use 12 threads.

| Step | CPU | GPU |
|---|---|---|
| Store the photons | 6 ms | 1 ms |
| Build the map with [a radius for each photon](guides/radius.md#a-radius-from-the-neighbours-knn), `Radius::knn` | 103 ms | 5.2 ms |
| Build the map with [one radius for all](guides/radius.md#one-shrinking-radius-global), `Radius::global` | 15 ms | 2.5 ms |
| Gather the photons around every pixel's surface point | 98 ms | 3.4 ms |
| Pick one photon for every pixel | 128 ms | 4.7 ms |
| Gather the photons around one point in fog for every pixel | 214 ms | 14 ms |
| Gather the photons along every pixel's ray through fog | 6.9 s | 145 ms |

A gather adds up the light of every photon near a point, and a pick chooses one of those photons at
random. Here a point has 16 photons near it on average, and a ray through the fog has 590. The time
grows with that number, so a smaller radius is faster.

The builds are for photons on a surface. In fog, a build with `Radius::knn` took 1.7 to 1.8 times
as long.

A [photon beam](guides/volumes.md#photon-beams-step-by-step) stores a whole segment of a photon's
path through fog instead of one point. With 100 000 beams, a build takes 196 ms on the CPU and
64 ms on the GPU. Finding the beams that every pixel's ray meets, 32 on average, takes 1.4 s and
140 ms.

A map takes 22 bytes of memory for each photon, plus your record.

## Against other libraries

The chart shows how many times faster CausticsKit is than the code you might use in its place. A
bar covers all the cases that we timed, with up to a million photons. Left of the dashed line, the
other code is faster.

![How many times faster the library is, for each row of the table below](images/performance.svg)

| Work | Compared with | Speed-up |
|---|---|---|
| CPU: gather within a radius | nanoflann | 0.99 to 1.43× |
| CPU: find the nearest photons | nanoflann | 1.00 to 1.24× |
| CPU: build with `Radius::knn` | nanoflann | 1.06 to 1.44× |
| CPU: build with `Radius::global` | nanoflann | 1.07 to 3.05× |
| CPU: SPPM lookups | pbrt-v4 | 1.8 to 6.6× |
| CPU: SPPM builds | pbrt-v4 | 0.93 to 2.8× |
| CPU: find beams along rays | Embree | 3.1 to 11× |
| CPU: build a map of beams | Embree | 0.07 to 1.28× |
| GPU: gather on surfaces | cuBQL | 0.90 to 1.03× |
| GPU: gather in fog | cuBQL | 1.11 to 1.17× |
| GPU: gather along rays through fog | cuBQL | 1.13 to 1.14× |
| GPU: gather with a limited radius | cuBQL | 1.18 to 1.38× |
| GPU: build with `Radius::knn` | cuBQL | 2.7 to 3.7× |
| GPU: build with `Radius::global` | cuBQL | 1.10 to 2.7× |
| GPU: find every photon's 16 neighbours | FRNN | 5.6 to 21× |

[nanoflann](https://github.com/jlblancoc/nanoflann) is a kd-tree,
[cuBQL](https://github.com/NVIDIA/cuBQL) builds bounding volume hierarchies, and
[FRNN](https://github.com/lxxue/FRNN) searches a grid. For
[pbrt-v4](https://github.com/mmp/pbrt-v4) we wrote our own version of the grid in its integrator
for [stochastic progressive photon mapping](guides/sppm.md) (SPPM). From
[Embree](https://github.com/RenderKit/embree) we use the curves that renderers draw hair with.

The library clearly loses in two places, and one of its SPPM builds on the CPU took 7% longer:

- **Large builds of beams on the CPU.** It cuts long beams into short pieces first, which takes
  14 times as long as Embree's build for 100 000 beams. The rays then run 11 times faster. For one
  image, the build and the rays together take 1.6 s instead of 15.4 s.
- **Gathers on a flat floor on the GPU, with `Radius::knn` and a million photons.** cuBQL takes 10%
  less time there. With `Radius::global`, the two are level.

## Which options are fast

- **On a GPU, keep the default photon map.** It is searched by ordinary GPU code. A map for the
  ray tracing cores took 1.03 to 4.2 times as long to search with the library's
  [batched calls](guides/gpu.md#three-ways-to-look-photons-up), and 1.8 to 3.6 times as long to
  build. A beam map does use the ray tracing cores by default. Its searches take about as long
  either way.
- **If only your CPU gathers but you have a GPU,** let it find the radii with
  [`knn_device`](guides/multi-device.md). Builds with `Radius::knn` are then 4 to 6 times
  faster.
- **Use `Radius::global` if you render many passes.** It builds 4 to 11 times faster than
  `Radius::knn` on a CPU and 1.5 to 3.6 times faster on a GPU.
- **[Limit the radius](guides/radius.md#limiting-the-radius-at-the-lookup) if your renderer finds
  most of the light without photons.** Limited to half of the radius that finds 16 photons,
  gathers were 1.7 to 3.5 times faster.
- **Give photons a time only if something moves.** With
  [motion blur](guides/motion-blur.md), gathers took 1.1 to 2.1 times as long. Builds took 1.8 to
  3.8 times as long on the CPU, and 2.2 to 6.6 times on the GPU, the most with a million photons.
- **Choose either [SPPM style](guides/sppm.md#two-ways-to-organise-the-lookup).** You can store the
  photons or the visible points. In two pbrt-v4 scenes, the build and the lookups together took the
  same time to within 12%.
- **[Guiding](guides/guiding.md) is cheap.** With 8 lights and 64 objects that cast caustics, a
  million guided photons cost 11 ms on the CPU and the update after each pass 3 ms.

## How we measured

Each time is for a build alone, or for one lookup in every pixel. The library and its rival take
turns on the same photons and must find the same ones. Only FRNN runs in a script of its own, on
photons spread in the same way. [bench/README.md](../bench/README.md) describes the scenes, the
settings of each rival and the commands to run it all yourself.
