# Maps across devices

One GPU builds the map, and other GPUs and the CPU look it up: the CPU where the host shades
in C++, the other GPUs for their share of the image. The calls are tier 5's
([tier5-extras.md](tier5-extras.md), The GPU), and [conventions.md](conventions.md), GPU,
gives their rules. Which device traces, builds and looks up is the host's: the library
schedules nothing across devices.

1. **Devices.** One `csk::Device` a GPU, each with its CUDA device, context and stream
   (`GpuDeviceDesc::cuda_device`, `cuda_context`, `stream`) and its own memory budget; they
   may share one CPU parent. A call makes its device's context current and restores the
   caller's, so one thread may drive several GPUs; calls on one object must not overlap
   (conventions.md, Devices and calls).
2. **Build on one GPU.** `gmap.build(deposits, radius)` over the GPU store its kernels
   filled, as `examples/gpu.cu` does. Each map has its own `PhotonMapDesc::gpu.accel`.
3. **Other GPUs.** `other.copy_from(gmap)`, `other` a map on another GPU, copies the photons
   and builds `other`'s own structure. From an IAS or GAS map the copy first lays the photons
   out on `gmap`'s GPU, in that GPU's budget. A copy at `gmap`'s generation makes no CUDA
   call, so a host may call it every pass.
4. **The CPU.** `gmap.download(cpu_map)` gives the map a CPU build of the same deposits would
   hold; `cpu_map.view<R>()` then serves `csk::gather` on any thread. Beam maps do the same:
   `other_beams.copy_from(gbeams)` and `gbeams.download(cpu_beams)` each cut their own pieces
   and build their own structure, and a beam copy runs nothing on `gbeams`' GPU.
5. **The reverse.** A CPU map whose `PhotonMapDesc::knn_device` is a GPU finds its `Knn`
   radii there (64 neighbours at most); each GPU then takes the map with `gmap.upload(map)`.
   The map keeps that device alive, so its CUDA objects must outlive the map.
6. **Each GPU traces a share.** `deposits.download(cpu_store, block)` appends a GPU store to
   one block of a CPU store. A build takes blocks by index (conventions.md, Determinism), so
   give each GPU a fixed block, then build on the CPU and upload to each GPU. Guide credits
   merge alike: each GPU's `guide.collect(cpu_guide)`, the CPU guide's `update`, and an
   `upload` to each GPU.
7. **What matches.** A copy or a download holds the source map's deposits, and its bytes
   unless it reorders them into kd order on the device: a download of a GPU-built IAS or GAS
   map, or a copy into a NONE map. Lookups are not bitwise: OptiX visits photons in no fixed
   order (sum with `FixedSum`), so xpu and multi-GPU images match one device's only
   statistically (conventions.md, Bits).

The check: an image split across devices has the one-device image's mean within noise, and
each device's map downloads to the same deposits.
