# How CausticsKit fits in your renderer

This page shows which work is yours, which is the library's, and the handful of objects that
pass between the two. It assumes you know what a photon map is. If not, read
[Photon mapping in ten minutes](photon-mapping.md) first.

## Who does what

| Your renderer | CausticsKit |
|---|---|
| Owns the scene and intersects rays | |
| Evaluates materials and samples lights | |
| Traces photons from the lights and hands each landing point to the library | Stores the photons, from any number of threads |
| | Builds the photon map and gives every photon a radius |
| Traces camera paths and asks for the photons near a point | Finds them and computes each photon's weight |
| Multiplies by the BSDF and adds the result to the pixel | |

The library never calls back into your scene. It sees only positions and a small record of
bytes that you attach to each photon. It therefore works with any scene representation, any
material model and any colour space.

## One pass from start to finish

```mermaid
flowchart LR
    T["Your photon tracer"] -- "push" --> D["PhotonDeposits"]
    D -- "build with a Radius" --> M["PhotonMap"]
    M -- "view" --> L["gather / pick"]
    L -- "photon and weight" --> C["Your camera paths"]
```

In code, the same pass reads as follows.

```cpp
csk::Device device{csk::DeviceDesc()};                 // once
csk::PhotonDeposits<csk::RgbPhoton> deposits(device);  // once
csk::PhotonMap map(device);                            // once

{
    auto block = deposits.block(0);
    block.push({position}, {-direction, flux});        // for every photon that lands
}                                                      // the block hands its photons over here

map.build(deposits, csk::Radius::knn());               // once per pass

auto photons = map.view<csk::RgbPhoton>();
csk::gather(photons, csk::Query{point}, csk::Kernel::Cone, [&](uint32_t i, float weight) {
    radiance = radiance + bsdf(photons[i].dir) * photons[i].flux * weight;  // for every lookup
});
```

## The objects

**`csk::Device`** owns what the other objects share: the worker threads, the memory budget and
the error state. A renderer makes one and keeps it for its lifetime.

**`csk::PhotonDeposits<R>`** is where photons go while you trace them. Each parallel task asks
for its own *block* and pushes into it, so threads rarely wait for each other.
[Threads, memory and errors](../guides/threads-memory-errors.md) has the details.

**A deposit** is one stored photon. It has two parts. The first is its position, which the
library reads. The second is a *record* `R`, which holds whatever your lookup needs and which
the library never reads. `csk::RgbPhoton` is a ready-made record with the photon's direction
and its RGB flux. Any plain struct of your own works too.

**`csk::PhotonMap`** is the search structure. `build` moves the photons out of the store, sorts
them into a search tree and gives each one a radius. The **`csk::Radius`** argument chooses how.
[Choosing a radius](../guides/radius.md) compares the choices.

**A view**, from `map.view<R>()`, is a small copyable handle on the built map. Lookups take a
view. A view stays valid until the map is built again or cleared.

**Lookups** are function templates that compile into your own code and call a lambda of yours
for each photon they find.

| Lookup | What it finds | Typical use |
|---|---|---|
| `csk::gather` | Every photon whose radius reaches the point, each with its weight | The standard estimate |
| `csk::pick` | One of those photons, chosen at random in proportion to its contribution | One cheap sample per lookup, as on a GPU |
| `csk::gather_knn` | The k nearest photons | Jensen's original estimate |
| `csk::gather_ray` | Every photon near a ray segment | [Volumes](../guides/volumes.md) |

## The three parts of the library

| Part | CMake target | What it is |
|---|---|---|
| Core | `CausticsKit::core` | Headers only, C++17. The lookups and the small maths around them. They also compile as CUDA device code. |
| Runtime | `CausticsKit::runtime` | A compiled library with a C API (`causticskit.h`) and a thin C++ wrapper (`causticskit.hpp`). Stores, builds, memory, errors and threads. |
| GPU | `CausticsKit::gpu` | Optional. The same stores and maps on a CUDA device, with OptiX acceleration structures. |

Most renderers link `CausticsKit::runtime` and include `<causticskit/causticskit.hpp>`, which
brings in the core too. A renderer written in C calls `causticskit.h` directly. The lookups are
C++ templates, so a C renderer wraps the ones it uses in a small C++ file.

## What to read for what

| You want to | Read |
|---|---|
| Add caustics to a path tracer | [Tutorial](../tutorials/path-tracer.md) |
| Pick a radius, or understand the kernels | [Choosing a radius](../guides/radius.md) |
| Trace photons on many threads, cap memory, handle errors | [Threads, memory and errors](../guides/threads-memory-errors.md) |
| Find out why the image is wrong | [Troubleshooting](../guides/troubleshooting.md) |
| Stop wasting photons in a large scene | [Guided emission](../guides/guiding.md) |
| Render caustics from glossy surfaces | [Glossy caustics with MIS](../guides/mis.md) |
| Render caustics in fog or smoke | [Volumes](../guides/volumes.md) |
| Render moving objects | [Motion blur](../guides/motion-blur.md) |
| Render with wavelengths instead of RGB | [Spectral rendering](../guides/spectral.md) |
| Keep everything on the GPU | [GPU rendering](../guides/gpu.md) |
| Use a CPU and several GPUs together | [Several devices](../guides/multi-device.md) |
| Re-render as the camera or scene changes | [Interactive rendering](../guides/interactive.md) |
| Implement SPPM, VCM, UPBP or Metropolis photon tracing | [Method guides](../README.md#methods) |
| Look up a function | [API reference](../reference/api.md) |
| Know exactly what a number means | [Conventions](../reference/conventions.md) |
