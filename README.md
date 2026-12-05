# OpenCaustics

Photon-mapping building blocks for renderers: deposit storage, lookup structures,
density estimation, radius schedules, emission guiding with visibility feedback,
and approximate MIS with path tracing. The renderer keeps its scene, rays, BSDFs,
lights, colour space, random numbers and render loop; the library never traces a
scene ray. This is Open PGL's division of labour, for photons.

- **Core** (`OpenCaustics::core`): header-only C++17 that also compiles for CUDA. The
  hot paths: lookups, emission warps, MIS, feedback credit, beam kernels.
  `opencaustics/optix_programs.h` holds an OptiX host's lookup programs.
- **Runtime** (`OpenCaustics::runtime`): a compiled library with a C ABI and a
  header-only C++ wrapper. Builds, learning, memory, errors and threads.

Status: pre-release (0.x). The design is in `PLAN.md`.

## Quickstart

Link the runtime:

```cmake
find_package(OpenCaustics 0.2 REQUIRED CONFIG)
target_link_libraries(my_renderer PRIVATE OpenCaustics::runtime)
```

Store photons where your light tracer's paths land, build a map each pass, and gather
at camera vertices:

```cpp
#include <opencaustics/opencaustics.hpp>

oc::Device dev{oc::DeviceDesc()};                  // automatic memory budget, all threads
oc::PhotonMap map(dev);

// Each pass:
oc::PhotonPass<oc::RgbPhoton> pass(dev);           // capacity from the memory budget
{
    auto block = pass.block(b);                    // any thread, one at a time per block
    block.push({hit}, {-dir, flux});               // at a diffuse hit after a specular one
}                                                  // a block appends what it holds when destroyed
if (!map.build(pass, oc::Radius::knn(16, scene_radius)))
    report(dev.error());                           // render this pass without photons

// At a camera vertex x seen from wo:
auto const view = map.view<oc::RgbPhoton>();
oc::gather(view, oc::Query{x}, oc::Kernel::Cone, [&](uint32_t i, float w) {
    L = L + bsdf(wo, view[i].dir) * view[i].flux * w;   // f without the cosine; w includes 1 / area
});
```

`examples/ocref/` is a complete CPU host to copy, a file per mode family (PLAN.md 4.6),
built as `build/bin/ocref`. S0, a point light, a mirror and the mirror's exact caustic, and
its photon walk, emission, lookup and passes are in `s0.h`; S1, a quad light, a Phong
caster or a sphere and a medium box, is in `s1.h`, with a path tracer in `pt.h`.

- `ocref tier1`: one pass from a `Power` guide (`trace`), the photon walk with roulette
  and the adjoint factor (`walk_photon`), a `Knn` map and a cone-filtered gather
  (`tier12.cpp`);
- `ocref tier1 knn`: Jensen's caustic map, the k nearest photons by `oc::gather_knn` in a
  `PerQuery` map (`flavours.cpp`);
- `ocref tier2`: progressive photon mapping, a new map each pass with `Radius::global`;
- `ocref c1`: tier 2's convergence to the exact caustic (the test `ocref_c1`);
  `ocref c1 klist`, the same through `oc::KList<3>` (`ocref_c1_klist`);
- `ocref tier3`: a `Pairs` guide that learns from the lookups (`guided.cpp`); `ocref c1
  pairs`, C1 under it (`ocref_c1_pairs`);
- `ocref sppm`: SPPM in both library styles, photon storing and classic, against C1's
  exact caustic (`sppm.cpp`, the test `ocref_sppm`);
- `ocref s1`: the path tracer's next-event estimation, BSDF sampling and MIS against each
  other, and the photon walk against them (the test `ocref_s1`);
- `ocref c3`, `ocref c2`: tier 4, the path tracer and a photon map under CK20's MIS
  (`hybrid.cpp`), against path tracing on a glossy caster's caustic (C3), and with an IOR-1
  sphere that must change nothing (C2);
- `ocref motion`: C5, C3's light and caster moving under a sensor that tracks them, the
  hybrid's timed photons against path tracing, moving and still (the test `ocref_c5`);
  `--static`, C3's hybrid image bitwise through timed photons that met nothing moving
  (`ocref_c5_static`);
- `ocref fog`: tier 5, S1's caster lighting a medium box, imaged by volume points
  (`oc::gather_ray`), beams and path tracing against each other (the tests `ocref_fog` and
  `ocref_fog_collision`, points stored at scatter events or at first collisions);
  `ocref fog --progressive`, both converging under shrinking radii (the test
  `ocref_fog_progressive`).

S1's modes (`s1`, `c3`, `c2`, `motion`, `fog`) take `aa`, which calibrates their checks.
`docs/validation-0.4.md` gives their results at 16 times CI's samples.

The integration pages walk through what each tier adds:
[tier 3, guided emission](docs/tier3-guided.md); [tier 4, the hybrid with path
tracing](docs/tier4-hybrid.md); [SPPM](docs/sppm.md); [tier 5, volumes, motion blur and the
GPU](docs/tier5-extras.md). They cite sources as PLAN.md 1 does, mr-sanders at 230e2ac.

`docs/conventions.md` says what a deposit's flux, the kernel weights and `Picked::scale`
mean, which side the cosine is on, what the walk owes adjoint scattering, what a volume
point's record and `gather_ray`'s kernel mean, what is deterministic, and what the GPU
runtime asks of a host's device code and OptiX pipeline.

## Building

Requirements: CMake 3.25, a C++20 compiler (GCC 11, Clang 14, MSVC 2022), oneTBB
(or `-DOPENCAUSTICS_TASKING=HOST`), and Embree 4 for photon beams
(`-DOPENCAUSTICS_ENABLE_BEAMS=OFF` to build without). Embedded with `add_subdirectory` or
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
| `OPENCAUSTICS_TASKING` | `TBB` | `HOST`: no oneTBB; the runtime's tasks run on the host's dispatcher (`OCDeviceDesc.dispatch`), or serially without one, and Embree's BVH builds on Embree's own |
| `OPENCAUSTICS_ENABLE_BEAMS` | `ON` | photon beams on the CPU (Embree 4) |
| `OPENCAUSTICS_ENABLE_GPU` | `OFF` | the GPU runtime (`opencaustics_gpu.h`; CUDA 12 or later, its shared runtime, whose major version an installed package requires of its host) and the target `OpenCaustics::gpu`: the runtime, CUDA's runtime and, in a build tree, the OptiX headers; without it, the GPU entry points fail with `OC_ERROR_UNSUPPORTED` |
| `OPENCAUSTICS_CUDA_ARCHITECTURES` | `75-virtual` | the GPU runtime's `CUDA_ARCHITECTURES` |
| `OPENCAUSTICS_OPTIX_INCLUDE` | empty: NVIDIA/optix-dev v9.1.0, fetched | the host's OptiX headers (7.1 or later, each release to 9.1 checked), never installed: the runtime compiles against them and takes the host's function table of their ABI only |
| `OPENCAUSTICS_API_NAMESPACE` | empty | puts every exported symbol in this namespace, so two builds can share a process; C++ hosts only, which write `OC_NAMESPACE_USE` once |
| `OPENCAUSTICS_LIBRARY_NAME` | `opencaustics`, or `opencaustics_<namespace>` | the runtime's file name |
| `OPENCAUSTICS_BUILD_TESTS`, `_BUILD_EXAMPLES`, `_INSTALL` | `ON` at top level, else `OFF` | tests, `ocref`, install rules |
| `OPENCAUSTICS_BUILD_BENCHMARKS` | `OFF` | `oc_bench` (`bench/README.md`) |
| `OPENCAUSTICS_BUILD_FUZZERS` | `OFF` | the libFuzzer targets, with the tests; clang only (`fuzz/README.md`) |
| `OPENCAUSTICS_ENABLE_SANITIZERS`, `_ENABLE_TSAN`, `_WARNINGS_AS_ERRORS` | `OFF` | ASan and UBSan, TSan, warnings as errors |

## License

Apache-2.0 OR MIT, at your option (`LICENSE-APACHE`, `LICENSE-MIT`).
