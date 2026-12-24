# GPU rendering

This guide is for a renderer that traces its photons and its camera paths on a CUDA device. It
shows how to store photons, build the map and look photons up without copying them to CPU
memory. You should know CUDA and have finished the [tutorial](../tutorials/path-tracer.md),
because each step here is a tutorial step moved to the device. Every exact rule, limit and
option is in the [GPU reference](../reference/gpu.md).

## The idea: photons stay on the device

The approach you would try first keeps the tutorial's code. Your kernel traces the photons, you
copy them to CPU memory, the library builds the map there, and you copy the map back for your
lookup kernel. This works. It also moves every photon across the bus twice in every pass, and
the GPU waits while the CPU builds.

CausticsKit can do each of its steps in device memory instead.

| Step | On the CPU, as in the tutorial | On the GPU |
|---|---|---|
| Store | Each task pushes into a block | Each device thread writes one slot of an array |
| Collect | A block hands its photons over when it is destroyed | `compact` packs the filled slots into the store |
| Build | `map.build`, on the library's threads | `map.build`, on the device |
| Look up | `csk::gather` or `csk::pick` on your threads | The same functions in your kernel, OptiX programs, or a batched call |

Two things change in your code.

- A device thread cannot grow a buffer. It writes its photon into a *slot*, one element of
  arrays that the store allocates in advance.
- Your kernels reach the library's data through *views*. A view is a small struct of device
  pointers that you pass by value, as a kernel argument or inside OptiX launch parameters.

To build, configure the library with `-DCAUSTICSKIT_ENABLE_GPU=ON`, link `CausticsKit::gpu` and
compile your CUDA sources as C++17 ([Installing](../getting-started/install.md)).

## The smallest GPU program

[`examples/gpu.cu`](../../examples/gpu.cu) is the quickstart's `caustic_map.cpp` with every
step on the device. Here is the file without its includes and without the lines that write
the image.

```cpp
__global__ void trace(scene::Scene s, csk::PhotonSlots<csk::RgbPhoton> slots) {
    uint32_t const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < slots.n)
        s.emit(0, i, slots.n, [&](csk::Vec3f x, csk::Vec3f wi, csk::Vec3f flux) {
            slots.store(i, {x}, {wi, flux});
        });
}

__global__ void lookup(scene::Scene s, csk::PhotonMapView<csk::RgbPhoton> view, csk::Vec3f* img) {
    uint32_t const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= scene::kPixels)
        return;
    csk::Vec3f L{};
    csk::gather(view, csk::Query{s.pixel(i)}, csk::Kernel::Cone, [&](uint32_t j, float w) {
        L = L + view[j].flux * (w * s.albedo / csk::pi<float>);
    });
    img[i] = L;
}

int main() {
    scene::Scene const s{};
    uint32_t const n = 1u << 18;
    csk::Device const gpu{csk::GpuDeviceDesc()}; // CUDA device 0: its primary context and the
                                                 // legacy stream, which the launches share
    if (!gpu)
        return util::fail(csk::Device());
    csk::DepositsDesc dd;
    dd.slots = n; // one a photon
    csk::PhotonDeposits<csk::RgbPhoton> deposits(gpu, dd);
    csk::PhotonMap map(gpu);

    trace<<<(n + 255) / 256, 256>>>(s, deposits.slots());
    if (!deposits.compact(n) || !map.build(deposits, csk::Radius::knn()))
        return util::fail(gpu);

    std::vector<csk::Vec3f> out(scene::kPixels);
    csk::Vec3f* img = nullptr;
    if (cudaMalloc(&img, out.size() * sizeof(csk::Vec3f)) != cudaSuccess)
        return 1;
    lookup<<<(scene::kPixels + 255) / 256, 256>>>(s, map.view<csk::RgbPhoton>(), img);
    // ... copy img to CPU memory and write gpu.pfm ...
}
```

**Set up.** The three objects are the tutorial's, with two differences. The device comes from a
`csk::GpuDeviceDesc`. The store is given `slots`, the number of photons one kernel launch can
write. The map makes a search tree in device memory, as a CPU map makes one in CPU memory. The
search through that tree is called the *tree walk* on these pages.

**Step 1: store photons.** `deposits.slots()` returns a view that the `trace` kernel takes by
value. Each device thread traces one photon and calls `slots.store` if the photon lands. The
first argument is the slot to write, here the photon's own index. The other two are the
position and the record, as in the tutorial's `block.push`.

**Step 2: compact and build.** `deposits.compact(n)` moves the filled slots among the first `n`
into the store. `map.build` then builds the map on the device, with the same arguments as on
the CPU. Both calls first wait for the work queued on the device's stream. The `trace` kernel
runs on that stream, so the program needs no synchronisation of its own.

**Step 3: gather.** On a GPU map, `map.view<csk::RgbPhoton>()` holds device pointers, and the
`lookup` kernel takes it by value. Inside the kernel, `csk::gather` and its lambda are the
tutorial's code unchanged. The lookups are templates that compile as device code.

The later snippets on this page are sketches with your renderer's names.

## Making a GPU device

A GPU device stands for one GPU, one CUDA context and one stream. Every field of its
description is optional.

```cpp
#include <optix.h> // only for the OptiX lookups, and before the library's header
#include <causticskit/causticskit.hpp>

csk::GpuDeviceDesc desc;
desc.cuda_device = 1;               // CUDA's device number. The default is 0.
desc.cuda_context = context;        // your CUcontext. The default is the primary context.
desc.stream = stream;               // your cudaStream_t. The default is the legacy default stream.
desc.optix_context = optix_context; // your OptixDeviceContext, on the same CUDA context
csk::Device gpu{desc};
if (!gpu)
    return util::fail(csk::Device()); // prints why creation failed
```

Each library call that does CUDA work makes the device's context current, queues its work on
the device's stream, and restores your thread's context before it returns. Launch the kernels
that write slots or read views on the same stream. If you use another stream, synchronise it
yourself before the library call that follows.

The context, the stream and the OptiX context stay yours and must outlive the device. The
[GPU reference](../reference/gpu.md) covers the rest under Devices and Memory: how CUDA numbers
GPUs, OptiX SDKs before version 9, a CPU device as parent, and the memory budget.

## Storing photons from device code

A GPU store has two parts. The slots are scratch arrays that one kernel launch writes. The
store itself holds the photons that `compact` has collected from the slots since the last
build.

```cpp
csk::DepositsDesc dd;
dd.slots = 1u << 20;    // photons one launch can write
dd.capacity = 8u << 20; // photons the store holds before a build. 0 means the same as slots.
csk::PhotonDeposits<csk::RgbPhoton> deposits(gpu, dd);

for (uint32_t w = 0; w < 8; ++w) {
    trace<<<grid, block>>>(scene, deposits.slots(), w); // your kernel calls slots.store(i, ...)
    if (!deposits.compact(dd.slots))
        return util::fail(gpu);
}
```

In the kernel, each thread writes a slot of its own, so `slots.store` needs no atomic
operation. A thread whose photon does not land calls nothing, and its slot stays empty.

`compact(count)` appends the filled slots among the first `count` to the store and marks them
empty again. It keeps the slot order, so the store holds the same photons in the same order
whichever device thread ran first.

A *wave* is the photons of one launch, and a pass can consist of several waves, as above. If
they exceed the capacity, `compact` returns false and the device holds `CSK_ERROR_CAPACITY`. The
[GPU reference](../reference/gpu.md) covers overflow, timed stores and building from device
arrays of your own, under Stores and Building.

## Building the map

```cpp
csk::PhotonMapDesc md;
md.gpu.accel = CSK_GPU_ACCEL_NONE; // the default. CSK_GPU_ACCEL_IAS and _GAS use OptiX.
csk::PhotonMap map(gpu, md);

if (!map.build(deposits, csk::Radius::knn()))
    return util::fail(gpu);
```

`build` takes the photons out of the store, gives each a radius and builds the search structure,
all on the device. It returns when the map is ready. A failed build behaves as on the CPU
([Threads, memory and errors](threads-memory-errors.md)).

The `gpu.accel` field is fixed when you create the map. It decides which structure the build
makes, and with it which lookups can read the map. The default is the search tree. The two OptiX
structures need a device with an OptiX context. On a device without one, creating such a map
fails. The `csk::PhotonMap` is then empty, and the device holds `CSK_ERROR_INVALID_ARGUMENT`.

The radius choices are those of [Choosing a radius](radius.md). Two of them have limits on a
GPU, which the [GPU reference](../reference/gpu.md) lists under Limits.

## Three ways to look photons up

| | Tree walk | OptiX structure | Batched calls |
|---|---|---|---|
| The search runs | In your kernel or OptiX program | In OptiX traversal, on the ray tracing cores | In the library |
| `gpu.accel` | `NONE` | `IAS` or `GAS` | Any |
| Needs an OptiX context | No | Yes | For `IAS` and `GAS` |
| You call | `csk::gather`, `csk::pick` | `csk::optix::gather`, `csk::optix::pick` | `map.find_pairs`, `map.pick` |
| You receive | A call of your lambda per photon, or one picked photon | The same, inside your OptiX programs | Device arrays of pairs or of picked photons |

- **Start with the tree walk.** It runs in any kernel and in any OptiX program, and its map is
  [faster to search than one for the ray tracing cores](../performance.md#which-options-are-fast).
- **Use the batched calls** if your renderer keeps camera vertices in queues and shades them in
  kernels, or if the work for each photon is heavy. They work on every kind of map.
- **Use an OptiX structure** if you want the search to run on the same hardware as your rays.
  Time it against the tree walk on your own scenes first.

In the tree walk and in OptiX, your lambda or visitor runs inside the search, once at every photon
found. Keep it small. If each photon needs a full BSDF evaluation, let `find_pairs` list the
pairs and evaluate them in a kernel of their own.

Keep your record small, because a gather that adds up the flux, or a pick, reads the record of
every photon it finds.

## Lookup 1: the tree walk in your own code

Pass `map.view<R>()` to your device code, and call the lookups there as on the CPU. The device
code can be a plain kernel, as in the example, or any OptiX program that finds the view in its
launch parameters.

The example gathers. `csk::pick` works the same way and returns one photon, chosen in
proportion to what it would add to the gather, and a scale. The estimate is
BSDF × flux × scale, and it averages to the gather's sum. The method is that of Conty Estevez
and Kulla (2020) [CK20 §6.1]. Bracketed keys are listed in the
[references](../reference/references.md).

```cpp
csk::Luminance const lum{{0.2126f, 0.7152f, 0.0722f}}; // your colour space's luminance weights
csk::Query q{x};
q.u = u; // one uniform random number in [0, 1)
csk::Picked const k =
    csk::pick(view, q, csk::Kernel::Uniform, csk::FluxLuminance<csk::RgbPhoton>{view, lum});
if (k)
    L = L + beta * bsdf(view[k.index].dir) * view[k.index].flux * k.scale;
```

## Lookup 2: an OptiX structure

A ray tracing GPU is built to find the boxes that a ray passes through, and the library turns a
photon lookup into that problem. Each photon becomes a box around the sphere of its radius. A
lookup becomes a ray of almost no length that starts at the query point. The boxes that hold
the point are the photons that may reach it. An intersection program tests each one exactly,
and an any-hit program hands the photons that pass to your code. Evangelou and co-authors
introduced this search [Eva21], and Kern, Brüll and Grosch use it to collect photons
[Kern23 §3.6].

On the CPU side, make the device with your OptiX context and the map with `CSK_GPU_ACCEL_IAS`.
After every build, copy `map.photons<csk::RgbPhoton>()` into your launch parameters, and set
the weights of the pick.

```cpp
// CPU side, after every build.
params.photons = map.photons<csk::RgbPhoton>();
// Your luminance weights. The default is 0, which picks nothing.
params.weight = {{{0.2126f, 0.7152f, 0.0722f}}};
```

On the device side, your programs call the bodies in
[`optix_programs.h`](../../include/causticskit/optix_programs.h).

```cpp
#include <causticskit/optix_programs.h>

struct Params {
    csk::optix::Photons<csk::RgbPhoton> photons;
    csk::RecordLuminance<csk::RgbPhoton> weight;
    // ... your renderer's own members ...
};
extern "C" __constant__ Params params;

extern "C" __global__ void __raygen__render() {
    // ... your camera path reaches a matte surface at x ...
    csk::Query q{x};
    q.u = u;
    csk::Picked const k = csk::optix::pick(params.photons, q, 0u, params.weight);
    if (k)
        L = L + beta * bsdf(params.photons[k.index].dir) * params.photons[k.index].flux * k.scale;
}

extern "C" __global__ void __intersection__pick() {
    csk::optix::photon_intersection(params.photons, csk::Kernel::Uniform, params.weight);
}
extern "C" __global__ void __anyhit__pick() {
    csk::optix::photon_anyhit();
}
```

The weight is a function object that the pick calls as `weight(record, data)`. Here it is the
luminance of the photon's flux. The third argument of `pick`, `0u` above, is a 32-bit word of
your own that arrives as `data`.

`csk::optix::gather` follows the same pattern with `gather_intersection` and `gather_anyhit<V>`
as its two programs. It calls a visitor of type `V` for each photon. `csk::KList<K>` is a
ready-made visitor that keeps at most K photons for you to shade after the search.

Each kind of lookup needs a hit group of its own, made of its intersection program and its
any-hit program. Your pipeline must allow custom primitives, the lookup's payload values and a
miss program for the lookup rays. The [GPU reference](../reference/gpu.md) lists every body,
the payload and the pipeline settings under OptiX program bodies, and explains `IAS` and `GAS`
under Acceleration structures. The examples do not include an OptiX pipeline. The shortest
complete programs in the repository are `tests/optix_link_raygen.cu` and
`tests/optix_link_hit.cu`.

## Lookup 3: batched calls

The batched calls take an array of query points in device memory and do the whole search inside
the library. They suit a renderer that first collects its camera vertices and then shades them.
`map.find_pairs` finds every pair of a query and a photon that `csk::gather` would visit, and
your kernel weighs the pairs.

```cpp
csk::GpuQueries q; // device pointers and strides. Here the queries are an array of csk::Query.
q.x = &queries->x.x;
q.r = &queries->r;
q.x_stride = q.r_stride = sizeof(csk::Query);
q.count = n;

csk::GpuPairs pairs(gpu);
bool const ok = map.find_pairs(q, pairs, [&](uint64_t first, uint64_t last) {
    csk::PairsView const found = pairs.view(); // the pairs of queries first to last - 1
    // A NONE map's view. For an IAS or GAS map, pass map.photons<csk::RgbPhoton>().
    weigh<<<(found.count + 255) / 256, 256>>>(found, map.view<csk::RgbPhoton>(), queries, sums);
});
```

The pairs arrive in batches. The library calls your function once for each batch that found
pairs, so do not rely on it to visit every query. The find must receive the same radii that your
kernel reads, which is why `q.r` is set above. Pair `k` is two indices, `found.query(k)` and
`found.deposit(k)`, and carries no weight. Your `weigh` kernel runs one thread per pair. It
computes the weight with `csk::kernel`, evaluates the BSDF, and adds the result to the query's
sum atomically. The [GPU reference](../reference/gpu.md) has a complete kernel under Batched
calls.

Queue that kernel on the device's stream. The pairs of a batch are overwritten when the search
for the next batch starts, and work queued on the stream runs before it.

`map.pick(q, desc)` is `csk::pick` for the whole array. Its `csk::GpuPickDesc` names three
device arrays: one random number per query going in, and one photon index and one scale per
query coming out. The call queues its work and returns without waiting, so a shading kernel
that you queue next on the same stream sees the results. The reference lists the fields and
shows the call.

## Check your work

**The example.** A GPU build puts the program at `build/bin/example_gpu`. Run it and
`build/bin/example_caustic_map`. The two programs trace the same photons and use the same radius
and kernel, so their images, `gpu.pfm` and `caustic_map.pfm`, should agree closely.

**Your renderer.** A device build gives each photon the radius that a CPU build of the same
photons gives it, and every route finds the same photons. The one exception is the rare photon
that lies within rounding of its radius. Look one pass up by two routes, and the two images
agree up to floating-point rounding. For a CPU route, `gmap.download(cpu_map)` copies a GPU map
into a CPU map ([Several devices](multi-device.md)).

The tutorial's check still applies to the finished renderer. The converged image must match
path tracing alone.

## Details

**One call at a time on each object.** Calls on one GPU object must not overlap. Separate
objects can be used from separate threads.

**Views expire.** A map's views are valid until its next build, upload, copy or clear, so fetch
them again after each build. A kernel that reads a view must be queued on the device's stream
before the call that replaces the map.

**Your own CUDA errors.** A library call that finds a pending CUDA error it did not cause does
nothing and fails with `CSK_ERROR_DEVICE`. When a CUDA call of your own fails, clear the error
with `cudaGetLastError()`.

**The other objects** also live on a GPU device and give views for device code. A `csk::Guide`
serves `csk::guide::sample` and `csk::guide::credit` in your kernels
([Guided emission](guiding.md)). A `csk::CullMask` serves `mark` and `keeps`
([Stochastic progressive photon mapping](sppm.md)). [Volumes](volumes.md) explains photon beams,
and the [GPU reference](../reference/gpu.md) covers beam stores and beam maps on a GPU device.
[Several devices](multi-device.md) covers maps shared between devices.
