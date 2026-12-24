# CausticsKit

[![CI](https://github.com/CausticsKit/causticskit/actions/workflows/ci.yml/badge.svg)](https://github.com/CausticsKit/causticskit/actions/workflows/ci.yml)

<p align="center">
  <img src="docs/images/cover.jpg" alt="Three renders with caustics: a swimming pool whose water throws patterns of light on its floor and wall, a prism that splits a beam of light into a spectrum in hazy air, and shafts of sunlight around a statue under water">
</p>
<p align="center"><sub>
  Rendered with <a href="https://wantonsushi.github.io/projects/mr-sanders/">mr-sanders</a>,
  which uses CausticsKit for its caustics.
</sub></p>

CausticsKit adds photon mapping to a renderer you already have. Your renderer keeps its scene,
rays, materials, lights and render loop. The library stores the photons you trace, builds a fast
search structure over them, and finds the photons near any point, on the CPU or the GPU.

Photon mapping renders caustics, the patterns of light that glass, water and mirrors focus onto
other surfaces and into haze or water. A path tracer finds this light only by chance. In the
renders above, photons draw the light on the pool's floor and wall, the spectrum that leaves the
prism and the shafts of sunlight under water. The [tutorial](docs/tutorials/path-tracer.md) adds
a photon map to a small path tracer step by step and shows its render with and without one.

## What using it looks like

```cpp
#include <causticskit/causticskit.hpp>

csk::Device device{csk::DeviceDesc()};
csk::PhotonDeposits<csk::RgbPhoton> deposits(device);
csk::PhotonMap map(device);

// 1. Store a photon where your light path lands, after it went through glass.
{
    auto block = deposits.block(task);    // one block for each parallel task
    block.push({position}, {-direction, flux});
}                                         // the block hands its photons to the store here

// 2. Build the map.
map.build(deposits, csk::Radius::knn());

// 3. On a camera path, add the photons near a surface point.
auto photons = map.view<csk::RgbPhoton>();
csk::gather(photons, csk::Query{point}, csk::Kernel::Cone, [&](uint32_t i, float weight) {
    radiance = radiance + bsdf(photons[i].dir) * photons[i].flux * weight;
});
```

## Where to start

| You | Start here |
|---|---|
| are new to photon mapping | [Photon mapping in ten minutes](docs/concepts/photon-mapping.md) |
| have a path tracer and want caustics in it | [Tutorial: caustics in your path tracer](docs/tutorials/path-tracer.md) |
| want to see the library run first | [Quickstart](docs/getting-started/quickstart.md) |
| want to know what the library covers | [How CausticsKit fits in your renderer](docs/concepts/overview.md) |
| render on the GPU | [GPU guide](docs/guides/gpu.md) |
| implement SPPM, VCM or UPBP | [Method guides](docs/README.md#methods) |
| want numbers | [Performance](docs/performance.md) |

The [documentation index](docs/README.md) lists every page.

## What is in the library

- **Photon maps.** Thread-safe storage, a parallel build, and lookups that run on any
  thread. A lookup returns every photon near a point, one photon chosen at random, or the k
  nearest.
- **Radius control.** A radius from each photon's neighbours with no scene-specific number,
  progressive photon mapping's shrinking radius, or your own radius at each lookup.
- **Guided emission.** The library learns where photons are useful and aims them there, so
  fewer photons are wasted in large scenes.
- **Combination with path tracing.** Weights that share glossy caustics between photons and
  path tracing without counting light twice.
- **Volumes.** Caustics in fog and smoke, with volume photons or photon beams.
- **Motion blur and spectral rendering.**
- **GPU.** The same maps in CUDA, with OptiX where the GPU has ray tracing cores.

The library never traces a ray, evaluates a material or samples a light. Those stay in your
renderer, so the library works with any scene representation.

## Building

CausticsKit needs CMake 3.25 and a C++20 compiler (GCC 11, Clang 14 or MSVC 2022). It uses
[oneTBB](https://github.com/uxlfoundation/oneTBB) for threads and
[Embree 4](https://github.com/RenderKit/embree) for photon beams, and you can build without
either.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
build/bin/example_path_tracer        # writes path_tracer.pfm
```

To use it from your own CMake project:

```cmake
find_package(CausticsKit 0.7 REQUIRED CONFIG)
target_link_libraries(my_renderer PRIVATE CausticsKit::runtime)
```

[Installing](docs/getting-started/install.md) covers `FetchContent`, the GPU build and every
build option.

## Status

CausticsKit is pre-release (0.7). It is tested on Linux and Windows. macOS has not been tested
in this release. Please report problems and questions as
[issues](https://github.com/CausticsKit/causticskit/issues).

## Citation

To cite CausticsKit, use this entry, which is also in [CITATION.bib](CITATION.bib):

```bibtex
@misc{causticskit,
  author = {Hughes, Euan},
  title  = {{CausticsKit}: a photon-mapping library for renderers},
  year   = {2026},
  note   = {https://github.com/CausticsKit/causticskit}
}
```

## License

Apache-2.0 OR MIT, at your option ([LICENSE-APACHE](LICENSE-APACHE), [LICENSE-MIT](LICENSE-MIT)).
With photon beams enabled, the library also compiles in Embree's SIMD headers, which are
Apache-2.0 ([NOTICE](NOTICE)).
