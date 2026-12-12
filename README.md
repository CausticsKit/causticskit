# CausticsKit

Photon-mapping building blocks for renderers: deposit storage, lookup structures,
density estimation, radius schedules, emission guiding with visibility feedback,
and approximate MIS with path tracing. The renderer keeps its scene, rays, BSDFs,
lights, colour space, random numbers and render loop; the library never traces a
scene ray. This is Open PGL's division of labour, for photons.

- **Core** (`CausticsKit::core`): header-only C++17 that also compiles for CUDA. The
  hot paths: lookups, emission warps, MIS, feedback credit, beam kernels.
  `causticskit/optix_programs.h` holds an OptiX host's lookup programs.
- **Runtime** (`CausticsKit::runtime`): a compiled library with a C ABI and a
  header-only C++ wrapper. Builds, learning, memory, errors and threads.
- **GPU** (`CausticsKit::gpu`, optional): the runtime's stores, maps and guide on a CUDA
  device, with OptiX acceleration structures where a host wants RT cores.

Status: pre-release (0.x), tested on Linux and Windows. macOS has not been tested in this release.

## Quickstart

```cmake
find_package(CausticsKit 0.6 REQUIRED CONFIG)
target_link_libraries(my_renderer PRIVATE CausticsKit::runtime)
```

Store photons where your light paths land, build a map, and gather at camera vertices:

```cpp
#include <causticskit/causticskit.hpp>

csk::Device const dev{csk::DeviceDesc()};            // automatic memory budget, all threads
csk::PhotonDeposits<csk::RgbPhoton> photons(dev);
{
    auto block = photons.block(b);                   // b: a work item; one thread at a time
    block.push({hit}, {-dir, flux});                 // at a diffuse hit after a specular one
}                                                    // appended when the block is destroyed
csk::PhotonMap map(dev);
if (!map.build(photons, csk::Radius::knn()))
    report(dev.error());                             // render without photons

auto const view = map.view<csk::RgbPhoton>();
csk::gather(view, csk::Query{x}, csk::Kernel::Cone, [&](uint32_t i, float w) {
    L = L + bsdf(wo, view[i].dir) * view[i].flux * w;   // f without the cosine; w includes 1 / area
});
```

## Examples

`examples/` has one short host a tier, each rendering a point light's caustic off a mirror
(`scene.h`) to a PFM, built as `build/bin/example_<name>`:

- `tier1.cpp`: one pass, a `Knn` map and Jensen's cone filter;
- `tier2.cpp`: progressive photon mapping, a pass a map under a shrinking `Radius::global`;
- `tier3.cpp`: guided emission, a `Pairs` guide learning from the lookups;
- `motion.cpp`: motion blur (tier 5), the light and mirror moving, the camera following;
- `fog.cpp`: a volume caustic (tier 5), volume points in fog under the mirror;
- `gpu.cu`: tier 1 on the GPU, with no photon on the host.

The pages cover the rest: [caustics in a path tracer](docs/path-tracer.md) and [in
media](docs/beams.md); [VCM](docs/vcm.md), [UPBP](docs/upbp.md) and [Metropolis photon
tracing](docs/metropolis.md) hosts; [maps across devices](docs/xpu.md), [per-query
radii](docs/radii.md), [spectral photons](docs/spectral.md) and [interactive
rendering](docs/interactive.md); [tier 3, guided emission](docs/tier3-guided.md); [tier 4,
the hybrid with path tracing](docs/tier4-hybrid.md); [SPPM](docs/sppm.md); [tier 5, volumes,
motion blur and the GPU](docs/tier5-extras.md). [Conventions](docs/conventions.md) says what the
numbers mean and what a host owes; [references](docs/references.md) lists the cited sources.
`tests/cskref` gates each tier statistically against exact caustics or path tracing (`ctest
-L consistency`).

## Building

Requirements: CMake 3.25, a C++20 compiler (GCC 11, Clang 14, MSVC 2022), oneTBB
(or `-DCAUSTICSKIT_TASKING=HOST`), and Embree 4 for photon beams
(`-DCAUSTICSKIT_ENABLE_BEAMS=OFF` to build without). Embedded with `add_subdirectory` or
`FetchContent`, the runtime links the host's `TBB::tbb` and `embree` targets if they are
defined before it, and otherwise the system's packages. When Embree has only a release
library, as in its packages, a TBB this lookup finds links its release library in Debug,
RelWithDebInfo and MinSizeRel too, so a process loads one TBB
(`cmake/CausticsKitTbbLikeEmbree.cmake`). On Windows, TBB's and Embree's DLL folders go on
`PATH` to run the tests.

```sh
cmake -S . -B build -G Ninja
cmake --build build
cmake --install build --prefix <dir>
```

| Option | Default | |
|---|---|---|
| `BUILD_SHARED_LIBS` | `OFF` | a shared runtime instead of a static one |
| `CAUSTICSKIT_TASKING` | `TBB` | `HOST`: tasks run on the host's dispatcher (`CSKDeviceDesc.dispatch`), or serially; needs no oneTBB |
| `CAUSTICSKIT_ENABLE_BEAMS` | `ON` | photon beams on the CPU (Embree 4); an installed package's component `beams` |
| `CAUSTICSKIT_ISA_DISPATCH` | `ON` | a second object of the SIMD kernels for x86-64-v3 (AVX2), picked at run time; where it cannot be built the configure says why (`cmake/CausticsKitIsa.cmake`). Set `OFF` where `CXX` holds a launcher (`"ccache g++"`) or Clang needs `--target`; on macOS a build whose objects fail the variant's check stops, naming this option |
| `CAUSTICSKIT_ENABLE_GPU` | `OFF` | the GPU runtime (CUDA 12 or later) and the target `CausticsKit::gpu`; an installed package's component `gpu`, whose hosts all need its CUDA major |
| `CAUSTICSKIT_CUDA_ARCHITECTURES` | `75-virtual` | the GPU runtime's `CUDA_ARCHITECTURES` |
| `CAUSTICSKIT_OPTIX_INCLUDE` | NVIDIA/optix-dev v9.1.0, fetched | the host's OptiX headers (7.1 or later), never installed |
| `CAUSTICSKIT_API_NAMESPACE` | empty | puts every exported symbol in this namespace, so two builds can share a process (C++ hosts, `CSK_NAMESPACE_USE`) |
| `CAUSTICSKIT_LIBRARY_NAME` | `causticskit`, or `causticskit_<namespace>` | the runtime's file name |
| `CAUSTICSKIT_BUILD_TESTS`, `_BUILD_EXAMPLES`, `_INSTALL` | `ON` at top level, else `OFF` | tests, examples, install rules |
| `CAUSTICSKIT_BUILD_BENCHMARKS` | `OFF` | `csk_bench` (`bench/README.md`) |
| `CAUSTICSKIT_ENABLE_SANITIZERS`, `_ENABLE_TSAN`, `_WARNINGS_AS_ERRORS` | `OFF` | ASan and UBSan, TSan, warnings as errors |

On Linux, a build without CMake compiles against `<dir>/include` as C++17 (C99 for
`causticskit.h` alone) and links the static runtime with the C++ compiler, as
`CausticsKitTargets.cmake` exports it: `-L<dir>/lib -lcausticskit -ltbb -lembree4` (`lib64`
where GNUInstallDirs picks it; `-ltbb` with TBB tasking or a TBB-built Embree, `-lembree4` with
beams, the name as `CAUSTICSKIT_LIBRARY_NAME`), and in a GPU build
`-lcudart -ldl -lrt -lpthread`, from the CUDA major it was built with.

## License

Apache-2.0 OR MIT, at your option (`LICENSE-APACHE`, `LICENSE-MIT`).
With beams enabled the runtime also compiles in Embree's SIMD headers, which are Apache-2.0
(`third-party/embree`, `NOTICE`).
