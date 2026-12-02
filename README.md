# OpenCaustics

Photon-mapping building blocks for renderers: deposit storage, lookup structures,
density estimation, radius schedules, emission guiding with visibility feedback,
and approximate MIS with path tracing. The renderer keeps its scene, rays, BSDFs,
lights, colour space, random numbers and render loop; the library never traces a
scene ray. This is Open PGL's division of labour, for photons.

- **Core** (`OpenCaustics::core`): header-only C++17 that also compiles for CUDA. The
  hot paths: lookups, emission warps, MIS, feedback credit, beam kernels.
- **Runtime** (`OpenCaustics::runtime`): a compiled library with a C ABI and a
  header-only C++ wrapper. Builds, learning, memory, errors and threads.

Status: pre-release (0.x). The design is in `PLAN.md`.

## Building

Requirements: CMake 3.25, a C++20 compiler (GCC 11, Clang 14, MSVC 2022), oneTBB
(or `-DOPENCAUSTICS_TASKING=HOST` with a host dispatcher), and Embree 4 for photon
beams (`-DOPENCAUSTICS_ENABLE_BEAMS=OFF` to build without).

```sh
cmake -S . -B build -G Ninja
cmake --build build
cmake --install build --prefix <dir>
```

Hosts use `find_package(OpenCaustics)` and link `OpenCaustics::runtime`.

## License

Apache-2.0 OR MIT, at your option (`LICENSE-APACHE`, `LICENSE-MIT`).
