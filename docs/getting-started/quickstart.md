# Quickstart

In a few minutes you will build the library, render an image with it, and read the smallest
complete program that uses it. If a step fails, [Installing](install.md) has the details.

## Build and run

You need CMake 3.25 or later, a C++20 compiler, oneTBB and Embree 4.
[Installing](install.md) has the package names for each system.

```sh
git clone https://github.com/CausticsKit/causticskit.git
cd causticskit
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCAUSTICSKIT_BUILD_TESTS=OFF
cmake --build build --parallel
build/bin/example_path_tracer
```

The last command prints `64 passes: path_tracer.pfm` after about a second and writes this image
to the current folder.

To build without oneTBB and Embree, add
`-DCAUSTICSKIT_TASKING=HOST -DCAUSTICSKIT_ENABLE_BEAMS=OFF` to the first `cmake` line. The
image is the same. On Windows with the Visual Studio generator, add `--config Release` to the
build line, and find the programs in `build\bin\Release`.

![A glass ball and a red matte ball on a floor. The glass ball focuses a bright caustic into
its own shadow.](../images/path-tracer-photons.png)

A PFM file holds floating-point pixels. [tev](https://github.com/Tom94/tev) opens it, and so do
most HDR image viewers.

## The examples

Every example is one short file in [`examples/`](../../examples) and builds to
`build/bin/example_<name>`.

| Example | What it shows | Explained in |
|---|---|---|
| [`path_tracer.cpp`](../../examples/path_tracer.cpp) | A complete small path tracer whose caustics come from a photon map | [Tutorial](../tutorials/path-tracer.md) |
| [`caustic_map.cpp`](../../examples/caustic_map.cpp) | The smallest use of the library: one pass, one map | Below |
| [`progressive.cpp`](../../examples/progressive.cpp) | Many passes with a shrinking radius | [Choosing a radius](../guides/radius.md) |
| [`guided.cpp`](../../examples/guided.cpp) | Photons aimed where they are useful | [Guided emission](../guides/guiding.md) |
| [`fog.cpp`](../../examples/fog.cpp) | A caustic in fog | [Volumes](../guides/volumes.md) |
| [`motion.cpp`](../../examples/motion.cpp) | Motion blur | [Motion blur](../guides/motion-blur.md) |
| [`gpu.cu`](../../examples/gpu.cu) | `caustic_map.cpp` on the GPU (GPU builds only) | [GPU rendering](../guides/gpu.md) |

All but the first render one tiny scene from [`scene.h`](../../examples/scene.h). A point light
sits under a tilted mirror, and the mirror throws a patch of light onto the floor. The camera
looks straight down, so every pixel is a point of the floor. The scene is this plain on purpose.
With no real ray tracing in the way, the library calls are easy to see.

## The smallest program

Here is the whole of `caustic_map.cpp` except its includes. It has the three steps that every
use of the library has.

```cpp
int main() {
    scene::Scene const s{};
    uint32_t const n = 1u << 18;
    csk::Device const dev{csk::DeviceDesc()};
    csk::PhotonDeposits<csk::RgbPhoton> deposits(dev);
    {
        auto block = deposits.block(0); // each parallel task fills a block of its own
        for (uint32_t i = 0; i < n; ++i)
            s.emit(0, i, n, [&](csk::Vec3f x, csk::Vec3f wi, csk::Vec3f flux) {
                block.push({x}, {wi, flux});
            });
    }
    csk::PhotonMap map(dev);
    if (!map.build(deposits, csk::Radius::knn()))
        return util::fail(dev);

    // The floor's radiance: its BSDF, albedo / pi, times each photon's flux and weight.
    auto const view = map.view<csk::RgbPhoton>();
    std::vector<csk::Vec3f> img(scene::kPixels);
    for (uint32_t i = 0; i < scene::kPixels; ++i)
        csk::gather(view, csk::Query{s.pixel(i)}, csk::Kernel::Cone, [&](uint32_t j, float w) {
            img[i] = img[i] + view[j].flux * (w * s.albedo / csk::pi<float>);
        });
    std::printf("%u photons stored: caustic_map.pfm\n", map.size());
    if (map.size() == 0 || !util::write_pfm("caustic_map.pfm", img, scene::kRes, scene::kRes))
        return 1;
    return 0;
}
```

**Set up.** `csk::Device` holds the library's threads, memory budget and errors. A program
makes one. `csk::PhotonDeposits<csk::RgbPhoton>` is the store that photons go into, and
`csk::RgbPhoton` is the record kept with each photon. It holds the direction the photon came
from and its RGB flux.

**Step 1: store photons.** `s.emit` is the example scene's photon tracer. It sends photon `i`
of `n` from the light and calls the lambda if the photon reaches the floor by way of the mirror.
The lambda receives the landing point `x`, the direction `wi` back toward where the photon came
from, and the photon's `flux`. `block.push` stores the three. The block hands its photons to the
store when it goes out of scope, which is why it has its own braces.

**Step 2: build the map.** `map.build` sorts the stored photons into a search structure and
gives each one a radius. `csk::Radius::knn()` sets a photon's radius to the distance of its 16th
nearest neighbour. The radius is therefore small where photons are dense and large where they
are sparse, and you choose no number. In the library the radius belongs to each photon, and a
lookup finds the photons whose own disc covers the point. With one radius for all photons, this
is the same as a disc around the lookup point. If the build fails, for example because memory
ran out, it returns false and the device holds the error message.

**Step 3: gather.** `csk::gather` finds every photon whose radius reaches the query point and
calls the lambda with the photon's index `j` and a weight `w`. The weight already includes the
division by the disc's area. `csk::Kernel::Cone` weighs a photon more the nearer it lies to the
point ([Choosing a radius](../guides/radius.md)). The radiance is the sum of BSDF × flux ×
weight. The floor is matte, so its BSDF is `albedo / pi`.

## Next

The [tutorial](../tutorials/path-tracer.md) puts these three steps into a real path tracer. It
also covers what this example leaves out: which photons to store, how to avoid counting light
twice, and how to make the image converge.
