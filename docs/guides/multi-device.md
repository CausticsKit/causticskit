# Several devices

This guide is for a renderer that uses several GPUs, or a GPU and the CPU, in one pass. It
shows how to build a photon map on one device and copy it to the others, and how to share one
guide between them. Read [GPU rendering](gpu.md) first. The exact rule for every call here is in
the [GPU reference](../reference/gpu.md), under Copies between devices. No example covers
several devices, so the code on this page is a sketch with your renderer's names.

## The idea: build once, then copy

Every device that looks photons up needs the photons of the current pass. The approach you
would try first repeats the pass on each device. Every device traces the same photons and
builds its own map. That works, and it pays for the tracing and the build once per device.

With CausticsKit, one device builds the map and the others receive a copy. The copy holds the
photons with their radii, so the receiving device builds only its own search structure. Each
device then looks photons up in its own way. A CPU thread can call `csk::gather` while one GPU
uses the tree walk and another uses OptiX.

The library schedules nothing across devices. You decide which device traces, which builds and
which looks up, and you make each copy with one call.

## One device object for each GPU

```cpp
csk::Device cpu{csk::DeviceDesc()};
csk::GpuDeviceDesc d0, d1;
d0.cuda_device = 0; // CUDA's device numbers
d1.cuda_device = 1;
csk::Device gpu0(cpu, d0), gpu1(cpu, d1); // the CPU device is their parent
```

Each GPU device has its own CUDA context, stream and memory budget. A library call makes its
device's context current and restores yours before it returns, so one thread can drive several
GPUs. The parent is optional. Its memory budget counts the copies in CPU memory that a store's
`download` and a guide's `collect` use.

## The copy calls

You make every copy with a call on the GPU object. Each call returns false if it fails, as a
build does.

| Call | What it copies |
|---|---|
| `gpu_map.upload(cpu_map)` | A CPU map into a GPU map |
| `gpu_map.download(cpu_map)` | A GPU map into a CPU map |
| `gpu_map.copy_from(other_gpu_map)` | A map of any GPU device into this GPU map |
| `gpu_store.download(cpu_store, block)` | A GPU store's photons into one block of a CPU store. The GPU store is then empty. |
| `gpu_guide.upload(cpu_guide)` | A CPU guide's probabilities into a GPU guide |
| `gpu_guide.collect(cpu_guide)` | A GPU guide's credits into a CPU guide. The GPU guide's credits return to zero. |

Beam maps and beam stores have the same calls as photon maps and photon stores
([Volumes](volumes.md)).

## One GPU builds, the others look up

```cpp
csk::PhotonMap map0(gpu0), map1(gpu1), cpu_map(cpu);

// each pass, after gpu0's kernels have filled the slots of store0:
if (!store0.compact(n) || !map0.build(store0, csk::Radius::knn()))
    return util::fail(gpu0);
map1.copy_from(map0);   // GPU 0 to GPU 1
map0.download(cpu_map); // GPU 0 to CPU memory
```

`copy_from` copies the photons from one GPU to the other. It then builds the structure that the
destination's own `gpu.accel` asks for, so the two maps can serve different lookups. `download`
gives the CPU map the same photons and radii, in the order of a search tree. `cpu_map.view<R>()`
then serves `csk::gather` and `csk::pick` on any thread, as in the tutorial.

## The CPU builds, the GPUs look up

If your renderer traces its photons on the CPU, build a CPU map as in the tutorial and upload it
to each GPU.

```cpp
csk::PhotonMapDesc md;
md.knn_device = gpu0.get(); // optional: gpu0 finds the Radius::knn radii
csk::PhotonMap cpu_map(cpu, md);

cpu_map.build(deposits, csk::Radius::knn()); // deposits: a CPU store, filled as in the tutorial
map0.upload(cpu_map);
map1.upload(cpu_map);
```

The CPU map must not change while an upload reads it.

`knn_device` names a GPU device that finds the radii of a `Radius::knn` build for the CPU. The
map is the one that the CPU alone builds ([Determinism](../reference/determinism.md)). It takes
at most 64 neighbours. The map keeps the device alive, so the device's CUDA context and stream
must outlive the map. It makes large `Radius::knn` builds
[several times faster](../performance.md#which-options-are-fast).

## Every GPU traces a share

When several GPUs trace photons, bring every share into one CPU store, build there and upload
the map.

```cpp
csk::PhotonDeposits<csk::RgbPhoton> all(cpu);

// each pass, after each GPU has traced its share and compacted its own store:
store0.download(all, 0); // GPU 0 always fills block 0
store1.download(all, 1); // GPU 1 always fills block 1
cpu_map.build(all, csk::Radius::knn());
map0.upload(cpu_map);
map1.upload(cpu_map);
```

A build takes the blocks of a CPU store in the order of their numbers. Give each GPU a fixed
block, and the map does not depend on which GPU finished first. The CPU store must have the
same record type and the same `timed` setting as the GPU stores.

You divide a photon's flux by the number of photons that the pass emits
([Conventions](../reference/conventions.md#a-photons-flux)). Here that number is the total over
all GPUs.

## One guide for every device

A guide learns from the credits of every lookup ([Guided emission](guiding.md)). When several
devices look photons up, their credits must meet in one guide. Keep that guide on the CPU
device and give each GPU a copy.

```cpp
csk::Guide guide(cpu); // built as in Guided emission
csk::Guide g0(gpu0), g1(gpu1);

for (uint32_t k = 0; k < passes; ++k) {
    if (k >= 1)
        guide.update(k); // folds in the credits collected so far
    g0.upload(guide);    // the probabilities for pass k
    g1.upload(guide);
    // ... each GPU's kernels sample its guide's view() and credit its feedback() ...
    g0.collect(guide);   // adds GPU 0's credits to the CPU guide
    g1.collect(guide);
}
```

The first `upload` also makes the tables on the GPU that `csk::guide::credit` adds to. A GPU
guide's views are valid until its next upload, so fetch `view()` and `feedback()` again after
each one. `collect` first lets the work queued on the device's stream finish, so it sees the
credits of the kernels that you launched there.

A renderer with one GPU does not need the CPU guide. A guide made on the GPU device takes
`build`, `update` and `reset` there, as on the CPU.

## Copy in every pass

Every map has a generation number, which `map.generation()` returns. A build gives the map a
new number, and a copy gives the destination the number of its source. A copy whose
destination already has the source's number makes no CUDA call. You can therefore make every
copy in every pass and need not track which maps changed. Guides work the same way. An `upload`
copies the probabilities only when the CPU guide has changed since the last upload.

## Check your work

Render the same scene on one device, and then split across your devices. The mean of the split
image must match the mean of the one-device image within noise. Each device's map must also
download to the same photons.

## Details

- **What matches.** A copy holds the photons of its source. Lookups on different devices do not
  agree bit for bit, because OptiX visits photons in no fixed order. Images from several
  devices match a one-device image statistically. Sum with `csk::FixedSum` where the order of
  the visits must not matter ([Determinism](../reference/determinism.md)).
- **Threads.** One thread can drive several GPUs. Calls on one object must not overlap.
- **Memory.** A `copy_from` out of an `IAS` or `GAS` map into a `NONE` map first lays the
  photons out on the source's GPU, so it needs room in that device's budget.
- **Failures.** If the copy of a store's `download` fails, the GPU store keeps its photons for
  another try. If the CPU store refuses the photons, they are dropped.
- **Restarts.** After you reset or rebuild the CPU guide, call `discard()` on each GPU guide
  before the next upload ([Interactive rendering](interactive.md)).
