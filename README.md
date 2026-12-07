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

Status: pre-release (0.x). The design is in `PLAN.md`.

## Quickstart

Link the runtime:

```cmake
find_package(CausticsKit 0.3 REQUIRED CONFIG)
target_link_libraries(my_renderer PRIVATE CausticsKit::runtime)
```

Store photons where your light tracer's paths land, build a map each pass, and gather
at camera vertices:

```cpp
#include <causticskit/causticskit.hpp>

csk::Device dev{csk::DeviceDesc()};                  // automatic memory budget, all threads
csk::PhotonMap map(dev);

// Each pass:
csk::PhotonPass<csk::RgbPhoton> pass(dev);           // capacity from the memory budget
{
    auto block = pass.block(b);                      // any thread, one at a time per block
    block.push({hit}, {-dir, flux});                 // at a diffuse hit after a specular one
}                                                    // a block appends what it holds when destroyed
if (!map.build(pass, csk::Radius::knn(16, scene_radius)))
    report(dev.error());                             // render this pass without photons

// At a camera vertex x seen from wo:
auto const view = map.view<csk::RgbPhoton>();
csk::gather(view, csk::Query{x}, csk::Kernel::Cone, [&](uint32_t i, float w) {
    L = L + bsdf(wo, view[i].dir) * view[i].flux * w;   // f without the cosine; w includes 1 / area
});
```

`examples/cskref/cskref.cpp` is a complete CPU host to copy (PLAN.md 4.6's tiers 1 and 2),
built as `build/bin/cskref`:

- `cskref tier1`: one pass from a `Power` guide (`trace`), the photon walk with roulette
  and the adjoint factor (`walk_photon`), a `Knn` map and a cone-filtered gather;
- `cskref tier2`: progressive photon mapping, a new map each pass with `Radius::global`;
- `cskref c1`: tier 2's convergence to an exact caustic (the test `cskref_c1`).

`docs/conventions.md` says what a deposit's flux, the kernel weights and `Picked::scale`
mean, which side the cosine is on, what the walk owes adjoint scattering, what is
deterministic, and what the GPU runtime asks of a host's device code and OptiX pipeline.

## Building

Requirements: CMake 3.25, a C++20 compiler (GCC 11, Clang 14, MSVC 2022), oneTBB
(or `-DCAUSTICSKIT_TASKING=HOST`), and Embree 4 for photon beams
(`-DCAUSTICSKIT_ENABLE_BEAMS=OFF` to build without). Embedded with `add_subdirectory` or
`FetchContent`, the runtime links the host's own `TBB::tbb` and `embree` targets if they are
defined before the library is added (with `FetchContent_MakeAvailable`, the host's Embree
listed first), unchecked for version, and looks up only the packages it has no target for. A
target defined later is not seen: the runtime then links the system's package, a second Embree
beside the host's.

```sh
cmake -S . -B build -G Ninja
cmake --build build
cmake --install build --prefix <dir>
```

| Option | Default | |
|---|---|---|
| `BUILD_SHARED_LIBS` | `OFF` | a shared runtime instead of a static one |
| `CAUSTICSKIT_TASKING` | `TBB` | `HOST`: no oneTBB; the runtime's tasks run on the host's dispatcher (`CSKDeviceDesc.dispatch`), or serially without one, and Embree's BVH builds on Embree's own |
| `CAUSTICSKIT_ENABLE_BEAMS` | `ON` | photon beams on the CPU (Embree 4) |
| `CAUSTICSKIT_ENABLE_GPU` | `OFF` | the GPU runtime (`causticskit_gpu.h`; CUDA 12 or later, its shared runtime, whose major version an installed package requires of its host) and the target `CausticsKit::gpu`: the runtime, CUDA's runtime and, in a build tree, the OptiX headers; without it, the GPU entry points fail with `CSK_ERROR_UNSUPPORTED` |
| `CAUSTICSKIT_CUDA_ARCHITECTURES` | `75-virtual` | the GPU runtime's `CUDA_ARCHITECTURES` |
| `CAUSTICSKIT_OPTIX_INCLUDE` | empty: NVIDIA/optix-dev v9.1.0, fetched | the host's OptiX headers (7.1 or later, each release to 9.1 checked), never installed: the runtime compiles against them and takes the host's function table of their ABI only |
| `CAUSTICSKIT_API_NAMESPACE` | empty | puts every exported symbol in this namespace, so two builds can share a process; C++ hosts only, which write `CSK_NAMESPACE_USE` once |
| `CAUSTICSKIT_LIBRARY_NAME` | `causticskit`, or `causticskit_<namespace>` | the runtime's file name |
| `CAUSTICSKIT_BUILD_TESTS`, `_BUILD_EXAMPLES`, `_INSTALL` | `ON` at top level, else `OFF` | tests, `cskref`, install rules |
| `CAUSTICSKIT_BUILD_BENCHMARKS` | `OFF` | `csk_bench` (`bench/README.md`) |
| `CAUSTICSKIT_ENABLE_SANITIZERS`, `_ENABLE_TSAN`, `_WARNINGS_AS_ERRORS` | `OFF` | ASan and UBSan, TSan, warnings as errors |

## License

Apache-2.0 OR MIT, at your option (`LICENSE-APACHE`, `LICENSE-MIT`).
