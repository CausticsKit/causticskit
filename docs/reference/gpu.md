# GPU reference

This page states the exact rules of the GPU runtime. It is for lookup.
[GPU rendering](../guides/gpu.md) teaches the same material in order and should be read first.
Bracketed keys refer to the [references](references.md).

C++ names are used throughout. Each `csk::` class wraps the C type of the same name with a `CSK`
prefix (`CSKGpu` for the slots and arrays), and each `...Desc` struct is the C struct with its
defaults filled in.

| Section | Contents |
|---|---|
| [Requirements](#requirements) | Versions, build option, headers |
| [Devices](#devices) | The description's fields, GPU numbers, OptiX versions, the parent |
| [Contexts and streams](#contexts-and-streams) | What a call does to your CUDA state |
| [Memory](#memory) | The budget, your own allocator, what each object holds |
| [Which calls wait](#which-calls-wait) | Calls that wait for the stream, and calls that queue |
| [Errors](#errors) | Codes, and CUDA errors that are yours or the library's |
| [Threads](#threads) | What may overlap |
| [Views](#views) | Every view, how long it is valid, views in launch parameters |
| [Layouts](#layouts) | The structs your device code reads and writes |
| [Stores on a GPU device](#stores-on-a-gpu-device) | Slots, capacity, `compact`, overflow |
| [Building on a GPU device](#building-on-a-gpu-device) | Inputs and rules of a device build |
| [Copies between devices](#copies-between-devices) | `upload`, `download`, `copy_from`, `collect`, generations |
| [Acceleration structures](#acceleration-structures) | `IAS`, `GAS`, `NONE` and their options |
| [OptiX program bodies](#optix-program-bodies) | Each body, the payload, what your pipeline provides |
| [Batched calls](#batched-calls) | Queries, `find_pairs`, `pick` |
| [Kernels on each route](#kernels-on-each-route) | Which kernels each lookup supports |
| [Limits](#limits) | Numeric limits, and per-query maps |
| [Floating point](#floating-point) | Compiler flags that change what a lookup finds |

## Requirements

| | Version |
|---|---|
| CUDA toolkit | 12 or later. Your application uses the same major version as the library. |
| OptiX headers, for the runtime | 7.1 or later |
| OptiX headers, for `optix_programs.h` in your programs | 7.0 or later |
| Language for your CUDA sources | C++17 |

The library is built with `-DCAUSTICSKIT_ENABLE_GPU=ON`, and your target links
`CausticsKit::gpu`. A build without the option fails every GPU device creation with
`CSK_ERROR_UNSUPPORTED`, and `Device::supports("gpu")` returns false.

| Header | Contents | Includes CUDA or OptiX |
|---|---|---|
| `core.h` | The lookups and every view, as CPU and device code | No |
| `gpu.h` | The views specific to the GPU: slots, `optix::Photons`, `Records`, `PairsView` | No |
| `optix_programs.h` | The OptiX program bodies | `<optix_device.h>` |
| `causticskit.hpp` | The runtime's classes, for the code that creates objects | No |

## Devices

A GPU device is one GPU, one CUDA context and one stream.

```cpp
explicit csk::Device(CSKGpuDeviceDesc const& desc);                   // no parent
csk::Device(csk::Device const& parent, CSKGpuDeviceDesc const& desc); // a CPU device as parent
```

`csk::GpuDeviceDesc` derives from `CSKGpuDeviceDesc` and sets the defaults below.

| Field | Default | Meaning |
|---|---|---|
| `cuda_device` | 0 | CUDA's device number, as `cudaSetDevice` takes it |
| `cuda_context` | null | A `CUcontext` on that GPU. Null selects the GPU's primary context, which the device retains. |
| `stream` | null | A `cudaStream_t` of that context. Null selects the legacy default stream. |
| `optix_context` | null | An `OptixDeviceContext` on that context. Needed for `IAS` and `GAS` maps. |
| `optix_function_table` | see below | Your OptiX function table |
| `optix_abi_version` | see below | Your `OPTIX_ABI_VERSION` |
| `memory_budget` | `CSK_MEMORY_BUDGET_AUTO` | See [Memory](#memory) |
| `error`, `error_user` | null | The error callback. Null selects the parent's, if there is a parent. |
| `alloc`, `free`, `alloc_user` | null | Your device allocator. Set both functions or neither. Null selects `cudaMalloc` and `cudaFree`. |

**GPU numbers.** `cuda_device` follows `CUDA_DEVICE_ORDER`, which puts the fastest GPU first by
default. `nvidia-smi` lists GPUs in PCI order, which can differ. To address one particular GPU,
use its UUID. `nvidia-smi -L` prints it, `cudaDeviceProp::uuid` holds it, and
`CUDA_VISIBLE_DEVICES=GPU-<uuid>` selects it.

**The OptiX table.** With an OptiX context, the device needs your function table and ABI
version. `csk::GpuDeviceDesc` fills both if OptiX 9's `<optix_function_table.h>` is included
before `causticskit.hpp`, which `<optix.h>` does in CPU code. With an earlier SDK, set
`optix_function_table = &g_optixFunctionTable` and `optix_abi_version = OPTIX_ABI_VERSION`
yourself. An ABI version that differs from the library's fails device creation with
`CSK_ERROR_VERSION_MISMATCH`.

**The parent** is a CPU device or none. The GPU device keeps it alive. The parent supplies the
error callback when the description has none, and its memory budget accounts for the copies in
CPU memory that GPU objects keep. Those are the copies made by `Guide::collect` and by a
store's `download`. Maps, guides and stores of any CPU device can be copied to and from a GPU
device's objects, whether or not that CPU device is the parent.

```cpp
csk::Device cpu{csk::DeviceDesc()};
csk::Device gpu(cpu, csk::GpuDeviceDesc());
```

**Ownership.** The CUDA context, the stream and the OptiX context stay yours and must outlive
the device. Two GPU devices can share one GPU.

**If creation fails,** the `csk::Device` is empty and converts to false.
`csk::Device().error(&message)` returns the reason on the same thread.

**Wrong device.** A call that its object's device cannot do fails with
`CSK_ERROR_INVALID_OPERATION`. Examples are `slots()` on a CPU store and `copy_from` on a CPU
map.

## Contexts and streams

- A call that does CUDA work makes the device's context current, queues its work on the
  device's stream, and restores the calling thread's context before it returns. One thread can
  therefore drive several GPU devices.
- The library reads what your device code wrote only after the work already queued on the
  device's stream has finished. This covers `compact`, the builds, `Guide::collect`,
  `Guide::update` and `Guide::reset`. Work that you queue on any other stream is yours to
  finish first.
- `clear`, `Guide::discard` and each range of `run_passes` zero memory on the device's stream
  without waiting. Launch the kernels that fill that memory on the same stream, or wait for the
  stream first.
- The two functions of `PhotonMap::run_passes` run on the calling thread with the map's context
  current.
- The allocator callbacks run with the device's context current.

## Memory

**The budget.** `GpuDeviceDesc::memory_budget` and `Device::set_memory_budget` take one of
three values.

| Value | Meaning on a GPU device |
|---|---|
| `CSK_MEMORY_BUDGET_AUTO`, the default | The GPU's free memory less 225 MiB, plus what the device already holds |
| 0 | Unlimited |
| A number of bytes | That budget |

- With no more than 225 MiB free, `AUTO` is refused. Device creation and `set_memory_budget`
  then fail with `CSK_ERROR_OUT_OF_MEMORY`.
- With `AUTO`, make your own large device allocations before you create the device, so that the
  budget sees them.
- The GPU device's budget counts device memory. The parent's budget counts the copies in CPU
  memory.
- `Device::stat("memory.bytes")` and `stat("memory.budget")` report the bytes held and the
  budget of the device you ask.

**Your own allocator.** Set `alloc` and `free` to route every device buffer through your pool.
Their types are `CSKGpuAllocFunction` and `CSKGpuFreeFunction`.

```cpp
void* alloc(void* user, void* stream, size_t bytes, size_t alignment);
void free(void* user, void* stream, void* ptr, size_t bytes, size_t alignment);
```

- `alloc` returns `bytes` of device memory aligned to `alignment`, or null to refuse. The
  alignment is a power of two, at most 128. A refusal fails the library call with
  `CSK_ERROR_OUT_OF_MEMORY`. The library clears a CUDA error that your `alloc` leaves pending.
- `free` receives each pointer back with its size and alignment. It is called once the work
  that uses the pointer is queued on `stream`. It must not hand the memory out again before
  that work has run, as with `cudaFreeAsync`.
- `stream` is the device's stream.
- Set `memory_budget` to 0 with a pool, because the memory that a pool caches looks used to
  `AUTO`. The device then only counts bytes, and your `alloc` decides what fits.
- After a refusal, a find retries with half its batch and keeps that size. A `run_passes` build
  does the same with its range, except with `Radius::knn`.
- Without your own allocator, memory is freed with `cudaFree`, which waits for the whole
  device.
- A pool that keeps freed memory makes builds faster, because every build allocates and frees
  device memory. `cudaMallocAsync` with a release threshold above the pool's size is one.

**What each object holds between calls.**

| Object | Holds its device memory until |
|---|---|
| Photon map | `clear` or release for the photon array of an `IAS` or `GAS` map. The next build for everything else ([Building on a GPU device](#building-on-a-gpu-device)). Its pick pipeline stays until release. |
| Store, guide, cull mask | Release |
| `GpuPairs` | Release. Its buffers grow and never shrink. |

A `GpuPairs` takes 8 bytes per pair, about 16 bytes per query of a batch that a photon find
sorts, and 4 bytes per camera window of a beam find. A beam find takes more where windows cross
many beams, as at the focus of a caustic. A cull mask takes 512 KiB. A guide's visibility takes
16 bytes per cell.

## Which calls wait

A call that waits returns after the device's stream has finished the call's work. A call that
queues returns at once, and its work runs in stream order.

| Behaviour | Calls |
|---|---|
| Waits | Creating a `PhotonDeposits`, a `BeamDeposits` or a `CullMask` |
| Waits | `PhotonMap::build`, `BeamMap::build`, `run_passes`, and a CPU map's `Radius::knn` build with a `knn_device` |
| Waits | `upload`, `download` and `copy_from` of both kinds of map |
| Waits | `compact` and `download` of both kinds of store |
| Waits | `Guide::build`, `update`, `reset`, `upload` and `collect` |
| Waits | Each search of a `find_pairs`, because it reads the number of pairs |
| Queues | `PhotonMap::pick`. A map's first pick under `IAS` or `GAS` creates its pipeline and waits. |
| Queues | `clear` of both kinds of store, `CullMask::clear`, `Guide::discard` |
| Queues nothing | `clear` of both kinds of map, although freeing the memory may wait |
| No CUDA call | `slots()`, `arrays()`, `view()`, `photons()`, `records()`, `handle()`, `size()`, `generation()`, `feedback()`, `GpuPairs::view()` |

A call with nothing to do makes no CUDA call either:

- An `upload`, `download` or `copy_from` whose destination already has the source's generation
  ([Copies between devices](#copies-between-devices)).
- A guide `upload` with nothing to copy.
- A photon store's `compact(0)`, and the `download` of an empty store.
- A `collect` or `discard` on a guide without feedback tables.

A beam store's `compact` always makes a CUDA call, because it reads the wave's count from the
device. A *wave* is the photons of one launch.

**Releasing.** A `GpuPairs` that has searched an `IAS` or `GAS` map, and a map that has picked
under `IAS` or `GAS`, wait for the stream when they are released. Other releases only free
memory, under the rule for `free` in [Memory](#memory).

## Errors

A failed call returns false or an empty object and records the error on its device, as on the
CPU ([Threads, memory and errors](../guides/threads-memory-errors.md)).

| Code | On a GPU device |
|---|---|
| `CSK_ERROR_UNSUPPORTED` | The build has no GPU runtime, or the combination is not supported, see [Limits](#limits) |
| `CSK_ERROR_INVALID_ARGUMENT` | An argument is out of range or of the wrong kind. Examples are an `IAS` or `GAS` map on a device without an OptiX context, `slots` outside 1 to `INT_MAX`, a pointer or stride that is not a multiple of 4, and a beam with a negative radius. |
| `CSK_ERROR_INVALID_OPERATION` | The object's device cannot do the call, or the object is in the wrong state |
| `CSK_ERROR_OUT_OF_MEMORY` | The budget or your allocator refused |
| `CSK_ERROR_CAPACITY` | A store outgrew its capacity, or a map outgrew the limit of its structure |
| `CSK_ERROR_VERSION_MISMATCH` | Your OptiX ABI version is not the library's |
| `CSK_ERROR_DEVICE` | A CUDA or OptiX call failed. The message names it. |

**CUDA errors that are not the library's.** A library call can find a pending CUDA error that
it did not cause. It then does nothing, fails with `CSK_ERROR_DEVICE`, and leaves the error for
your code to read. There are three exceptions. Releases and map `clear` still free their
memory. A GPU guide's `build` still empties the guide. A CPU map's `knn_device` step reports a
warning, and the CPU computes the radii.

**The library's own CUDA errors.** The library consumes the errors it causes. After a sticky
CUDA error, one that CUDA never clears, every later call that makes a CUDA call fails.

**One CUDA runtime.** The first rule works only if your CUDA code and the library share one
CUDA runtime. The library links the shared runtime. CMake links the static one by default, so
set `CMAKE_CUDA_RUNTIME_LIBRARY` to `Shared` in your project.

## Threads

- Calls on one GPU object must not overlap.
- `PhotonMap::pick` is the exception. Several threads can pick in one map at once.
- `Guide::collect` can be called from any thread, also while rendering.
- Separate objects can be used from separate threads.

## Views

A view is a struct of device pointers that your device code receives by value. Every view is
standard-layout and trivially copyable, so launch parameters can hold it and are copied as
bytes.

| View | From | Used for |
|---|---|---|
| `PhotonSlots<R>` | `PhotonDeposits<R>::slots()` | `store(i, ...)` in your photon kernel |
| `BeamSlots<R>` | `BeamDeposits<R>::slots()` | `append(key, ...)` in your photon kernel |
| `PhotonArrays<R>` | `PhotonDeposits<R>::arrays()` | The store's photons, as the queries of a find |
| `PhotonMapView<R>` | `PhotonMap::view<R>()` | The tree walk: `csk::gather`, `csk::pick`, `csk::gather_ray`. On a GPU map, empty unless the map is `NONE`. |
| `optix::Photons<R>` | `PhotonMap::photons<R>()` | `csk::optix::pick` and `gather`. Empty for a `NONE` map and for a `Radius::per_query()` map. |
| `Records<R>` | `PhotonMap::records<R>()` | A photon's record and `host_bits` by index, for every kind of map |
| `Records<R>` | `csk::records(arrays)` | The same over a store's photons |
| `PairsView` | `GpuPairs::view()` | The pairs of a find's current batch |
| `BeamMapView<R>` | `BeamMap::view<R>()` | Your beam programs, or the pairs of a beam find |
| `guide::GuideView` | `Guide::view()` | `csk::guide::sample`, `aim`, `aim_infinite` |
| `guide::FeedbackView` | `Guide::feedback()` | `csk::guide::credit` |
| `CullMaskView` | `CullMask::view()` | `mark` and `keeps`, from any thread of any launch |

A map's view of the wrong record type is empty. The library compares `sizeof(R)` with the
map's record size.

### How long a view is valid

| View | Valid until |
|---|---|
| A map's `view`, `photons`, `records`, `handle` | The map's next build, upload, copy, download into it, or clear |
| A guide's `view` and `feedback` | The guide's next build, update, reset or upload |
| `PhotonSlots` | The store is released |
| `BeamSlots` | A `compact` grows the slots |
| A store's `arrays` | The store's next `compact`, `download`, `clear`, or a build from it |
| `PairsView` | The search for the next batch. The last batch stays until the next find. |
| `CullMaskView` | The mask is released |

The call that ends a view's life frees or overwrites the memory at once. A launch that reads
the view must therefore be queued on the device's stream before that call, or have finished.

### Views in OptiX launch parameters

- Declare parameters that hold a view as `extern "C" __constant__ Params params;`. The views
  have default member initializers, and a `__constant__` definition with dynamic initialization
  does not compile. A definition compiles only if every member of `Params` has an initializer.
- `offsetof` names a view's members for OptiX bound values
  (`OptixModuleCompileOptions::boundValues`). For example, bind `Photons::n` to 0 in a render
  without surface caustics, or `Photons::times` to null in a render without motion blur.

## Layouts

Records are your own type `R`. A record must be trivially copyable. On a GPU map its alignment
must be at most 8 bytes.

### `csk::PhotonHeader`, 24 bytes

One photon in a store, and in a map with an acceleration structure.

| Member | Type | Whose |
|---|---|---|
| `pos` | `Vec3f` | Yours: the photon's position |
| `radius` | `float` | The photon's radius. In a map, the build sets it. In a store it is yours, for `Radius::deposited()` and where the store's photons serve as queries. |
| `csk_reserved` | `uint16_t[3]` | The library's |
| `host_bits` | `uint16_t` | Yours: 16 free bits |

`csk::Deposit` is what you pass when you store a photon: `pos`, `radius` and `host_bits`.
`csk::PhotonTime` is `{t, h}`, a photon's time and the half width of its time kernel, both as
fractions of the shutter.

### `csk::PhotonBall`, 16 bytes

One photon of a map without an acceleration structure, on a GPU or a CPU. A GPU loads it with
one instruction.

| Member | Type | Meaning |
|---|---|---|
| `pos` | `Vec3f` | The photon's position |
| `radius` | `float` | Its kernel radius. Infinity in a `Radius::per_query()` map, where each query brings its own. |

### `csk::PhotonNode`, 64 bytes

One node of such a map's search tree. It holds two `csk::PhotonBox`es of 32 bytes, `side[2]`, one
for each of the two groups that it splits its photons into. A box has the corners `lo` and `hi` of
its photons' positions, their largest `radius`, and `csk_word`, which is the library's.

### `csk::PhotonSlots<R>`

| Member | Type | Meaning |
|---|---|---|
| `headers` | `PhotonHeader*` | One per slot |
| `records` | `R*` | One per slot |
| `times` | `PhotonTime*` | One per slot in a timed store, else null |
| `stored` | `uint8_t*` | 1 where a slot holds a photon |
| `n` | `uint32_t` | The number of slots |

`store(i, deposit, record, time = nullptr)` writes slot `i` as `Block::push` stores a photon on
the CPU.

- It zeroes the library's fields, writes the time in a timed store, and sets `stored[i]`.
- Without a `time`, a timed store records the whole shutter.
- It does not check `i` against `n`.
- A slot holds one photon. If your tracer can store one photon path more than once, give each
  store its own slot, for example slot `i * max_stores + j`, and size `slots` to match.

### `csk::BeamSlots<R>`

| Member | Type | Meaning |
|---|---|---|
| `headers` | `beam::Header*` | One per slot |
| `records` | `R*` | One per slot |
| `times` | `PhotonTime*` | One per slot in a timed store, else null |
| `keys` | `uint64_t*` | Each beam's sort key |
| `count` | `uint64_t*` | The number of appends in this wave, including those past `n` |
| `n` | `uint32_t` | The number of slots |

`append(key, header, record, time = nullptr)` takes the next free slot with an atomic add, from
any thread in any order, and returns false when the slots are full. It exists in CUDA device
code only. The key decides the beam's place in the store. A key made of the photon's index and
the number of beams that photon has appended reproduces the order of a CPU tracer.

### `csk::PhotonArrays<R>` and `csk::BeamArrays<R>`

Compact arrays in device memory. A store returns its own from `arrays()`. You can also fill
one with your own pointers and pass it to `build`.

| Member | `PhotonArrays<R>` | `BeamArrays<R>` |
|---|---|---|
| `headers` | `PhotonHeader const*` | `beam::Header const*` |
| `records` | `R const*` | `R const*` |
| `times` | `PhotonTime const*`, null if not timed | The same |
| `count` | `uint32_t` | `uint32_t` |

A store's `arrays()` is empty while the store has failed.

### `csk::PhotonMapView<R>`

The view of a CPU map and of a `NONE` GPU map. The tree walk reads it.

| Member | Type | Meaning |
|---|---|---|
| `balls` | `PhotonBall const*` | The photons: their positions and kernel radii |
| `records` | `R const*` | The records in the same order |
| `times` | `PhotonTime const*` | A timed map's, else null |
| `bits` | `uint16_t const*` | The photons' `host_bits` |
| `nodes` | `PhotonNode const*` | The search tree |
| `root` | `PhotonBox` | The box of all photons |
| `n` | `uint32_t` | The number of photons |
| `per_query` | `bool` | True in a `Radius::per_query()` map |

`m[i]` returns record `i`, `m.balls[i]` its photon and `m.host_bits(i)` its 16 bits.

### `csk::BeamMapView<R>`

The view of a beam map, from `BeamMap::view<R>()`.

| Member | Type | Meaning |
|---|---|---|
| `headers` | `beam::Header const*` | The beams |
| `records` | `R const*` | The records in the same order |
| `times` | `PhotonTime const*` | A timed map's, else null |
| `n` | `uint32_t` | The number of beams |
| `pieces` | `beam::GpuPiece const*` | The primitives of a GPU map with a structure, else null |
| `footprint` | `beam::PixelFootprint` | The map's pixel footprint |
| `instanced` | `bool` | True where the primitives are instances |

`m[i]` returns the record of beam `i`. `m.beam(p)` returns the beam of primitive `p`, and
`m.hit(p, q, h)` tests primitive `p` against a `beam::Query` or a `csk::Query`.

### `csk::optix::Photon<R>` and `csk::optix::Photons<R>`

The view of an `IAS` or `GAS` map. It is one array of `optix::Photon<R>`.

```cpp
template <class R> struct Photon {
    R record;
    PhotonHeader header;
};
```

The header starts at the record's size rounded up to a multiple of 4 bytes, so
`sizeof(Photon<R>)` is that offset plus 24.

| Member of `Photons<R>` | Type | Meaning |
|---|---|---|
| `photons` | `Photon<R> const*` | One per photon. The index is the OptiX primitive index. |
| `times` | `PhotonTime const*` | A timed map's, else null |
| `handle` | `uint64_t` | The `OptixTraversableHandle` that the lookups trace |
| `n` | `uint32_t` | The number of photons. With 0, a lookup traces nothing. |

`m[i]` returns record `i`, `m.header(i)` its header and `m.host_bits(i)` its 16 bits.

### `csk::Records<R>`

Records and `host_bits` by index, with strides, so that one kernel can serve every kind of map.

| Member | Type | Meaning |
|---|---|---|
| `base` | `unsigned char const*` | The first record |
| `bits` | `unsigned char const*` | The first photon's `host_bits` |
| `stride`, `bits_stride` | `uint32_t` | Bytes from one record, or one photon's `host_bits`, to the next |

`r[i]` returns record `i`, and `r.host_bits(i)` its 16 bits.

### `csk::PairsView`

| Member | Type | Meaning |
|---|---|---|
| `pairs` | `uint32_t const*` | Two words per pair |
| `count` | `uint32_t` | The number of pairs in the batch |

- `query(k)` is word 2k, the index of pair k's query in the array you passed to the find.
- `deposit(k)` is word 2k + 1, the index of the photon in the map. After a beam find it is the
  index of the beam.
- The pairs of a batch are in no particular order.
- Index a map's views with `deposit(k)`. When a store's photons are the queries, index
  `csk::records(store.arrays())` with `query(k)`, never with `deposit(k)`. The map's order is
  not the store's.

## Stores on a GPU device

`csk::DepositsDesc` on a GPU device:

| Field | Meaning |
|---|---|
| `slots` | The slots of one wave, from 1 to `INT_MAX`. A wave is the photons of one launch. A beam store grows its slots. |
| `capacity` | The photons the store holds, at most 2³² − 1. The default, 0, means `slots`. A beam store grows past it. |
| `timed` | Every photon has a `PhotonTime`. The default is false. |

| Call | Effect |
|---|---|
| `PhotonDeposits::compact(count)` | Appends the filled slots of [0, `count`) whose position, t and h are finite, in slot order. Marks them empty. Waits. |
| `BeamDeposits::compact()` | Appends the wave's beams in key order. Beams with equal keys keep no particular order. Grows the store as needed. Waits. |
| `clear()` | Empties the store, ends a failure, marks every slot empty and drops a wave's appends. Queued. |
| `download(into, block)` | Appends the store to one block of a CPU store with the same record size and timing, then empties the store. Waits. |
| `count()`, `capacity()`, `failed()` | As on the CPU |

**A photon store past its capacity** fails as a whole. The `compact` that overflows returns
false and sets `CSK_ERROR_CAPACITY`. Later calls of `compact` return false without a new error.
A build from the store fails with the stored error and empties it. `clear()` empties it too.

**A beam wave past its slots** keeps none of its beams. `compact` grows the slots, returns
false and reports `CSK_ERROR_CAPACITY` as a warning. Call `slots()` again, because the pointers
have changed, and trace the wave again.

**A failed `download`.** If the copy fails, the store keeps its photons for a retry. If the CPU
store refuses them, they are dropped.

## Building on a GPU device

| Call | Input |
|---|---|
| `PhotonMap::build(store, radius)` | A GPU store. The build empties it. |
| `PhotonMap::build(arrays, radius)` | Your own `PhotonArrays<R>` in the device's memory. The build copies them. In each header, `pos`, `radius` and `host_bits` are yours. |
| `PhotonMap::run_passes(store, count, radius, trace, use)` | As on the CPU. `trace` queues the waves of its range and compacts each. |
| `BeamMap::build(store)`, `BeamMap::build(arrays)` | The same for beams |
| `upload`, `download`, `copy_from` | Another map ([Copies between devices](#copies-between-devices)) |

- Every build first empties the map. A build that is refused or fails leaves the map empty.
- A CPU photon map keeps its arrays' memory from one build to the next. On a GPU, an `IAS` or
  `GAS` map keeps its photon array and grows it when a build needs more. Its acceleration
  structure, every array of a `NONE` map, and all of a GPU beam map are freed and allocated
  again in each build. A failed build and `clear` free everything.
- `Radius::knn` takes at most 64 neighbours on a GPU.
- A timed store builds with `Radius::knn` only, as on the CPU. Another radius fails with
  `CSK_ERROR_UNSUPPORTED`.
- A refused argument leaves the store as it was.
- A `Radius::per_query()` map gets no acceleration structure under `IAS` or `GAS`, see
  [Limits](#limits).
- After `CSK_ERROR_CAPACITY` or `CSK_ERROR_OUT_OF_MEMORY`, build over fewer photons.
  `run_passes` does this for you, except with `Radius::knn`, which it builds in one piece.
- Inside `run_passes`, a `compact` that overflows the store returns false without an error.
  Your `trace` function can then stop, and the library retries the range at half its size.
- A device build of a `NONE` map, and any device build with `Radius::knn`, gives the CPU
  build's map of the same photons, in the same order and with the same radii
  ([Determinism](determinism.md#gpu)).

**`PhotonMapDesc::knn_device`** is a field of a CPU map. It names a GPU device that computes
the `Radius::knn` radii of that map's builds, with at most 64 neighbours. The map keeps the
device alive. If the GPU step fails, the device receives a warning and the CPU computes the
radii.

## Copies between devices

[Several devices](../guides/multi-device.md) shows these calls in use. Each is a call on a GPU
object. The other object belongs to a CPU device, or for `copy_from` to any GPU device.

### Maps

| Call | Effect |
|---|---|
| `PhotonMap::upload(cpu)` | Copies a CPU map in its order and builds this map's structure. The CPU map must not change during the call. |
| `PhotonMap::download(cpu)` | Gives the CPU map the same photons and radii, in the order of a search tree |
| `PhotonMap::copy_from(from)` | Copies a map of any GPU device through CUDA's unified addressing and builds this map's structure |
| `BeamMap::upload(cpu)` | Copies a CPU beam map, then cuts its pieces and builds this map's structure |
| `BeamMap::download(cpu)` | Copies the beams. The CPU map cuts and builds them as a CPU build does, under the GPU map's pixel footprint. |
| `BeamMap::copy_from(from)` | As `upload`, from a beam map of any GPU device. No work runs on the source's device. |

- The destination's structure follows the destination's own `gpu.accel`.
- A photon `copy_from` out of an `IAS` or `GAS` map into a `NONE` map first lays the photons
  out on the source's GPU, within that device's memory budget.
- If a photon `copy_from` fails on the source's device, both maps stay as they were. A failed
  beam `copy_from` leaves the destination empty.
- A copy holds the source's photons, which are each position, radius, record, time and
  `host_bits`. The order of the photons and the library's own node fields can differ from the
  source's, so do not carry a photon index from one copy to another.

### Generations

`generation()` returns a map's generation number. A copy whose destination already has the
source's number makes no CUDA call.

| Event | The map's generation afterwards |
|---|---|
| Creation | 0 |
| A CPU map's build or clear | A new number that no other map or guide has had |
| A CPU map receives a `download` | The GPU map's number |
| A GPU map's device build | A new number, as for a CPU build |
| A GPU map's `upload` or `copy_from` | The source's number |
| A GPU map's clear | 0 |

A guide has a generation too, which `Guide::generation()` returns. Every build, update and reset
gives the guide a larger number that no other guide or map has had. The shared count wraps at
2³². A GPU guide takes the CPU guide's number when an `upload` copies the emission tables. A GPU
guide without emission tables has 0. An `update` of a power guide changes nothing, the number
included. [Guided emission](../guides/guiding.md) describes the pairs guide and the power guide.

### Stores

`PhotonDeposits::download(into, block)` and `BeamDeposits::download(into, block)` append a GPU
store to block `block` of a CPU store and then empty the GPU store. The CPU store must have the
same record size and the same `timed` setting. The data passes through a copy in CPU memory,
which the parent's budget counts. If the copy fails, the GPU store keeps its photons for
another try. If the CPU store refuses the photons, they are dropped.

### Guides

`from` and `into` must be guides of a CPU device. Otherwise the call fails with
`CSK_ERROR_INVALID_ARGUMENT`.

**`Guide::upload(from, parts)`** copies the parts that `parts` names. The default is
`CSK_GPU_GUIDE_EMISSION | CSK_GPU_GUIDE_FEEDBACK`.

| Part | Contents | When it is copied or made |
|---|---|---|
| `CSK_GPU_GUIDE_EMISSION` | The tables that `csk::guide::sample`, `aim` and `aim_infinite` read | When `from`'s generation is not the one copied last |
| `CSK_GPU_GUIDE_FEEDBACK` | The tables that `csk::guide::credit` adds to, one per channel | Allocated and zeroed when `from`'s cell count is not theirs |
| `CSK_GPU_GUIDE_VISIBILITY` | A pairs guide's visibility [CK20 eq. 6], which `update` and `reset` on the device need. 16 bytes per cell. | With the emission tables. Alone when the copy already has `from`'s emission tables and no visibility. |

- An upload of emission tables without `CSK_GPU_GUIDE_VISIBILITY` drops the visibility that the
  copy had.
- The feedback tables keep their credits when `from` is built or reset again with the same
  number of cells. Call `discard` to drop them.
- With the feedback tables, the guide keeps a copy of them in CPU memory for `collect`. The
  parent's budget counts it.
- A failed upload leaves the parts it was copying empty.

**`Guide::collect(into, channels)`** adds the GPU guide's credits to a CPU guide and sets them to
zero. `channels` is a set of bits, `1u << CSK_CHANNEL_SURFACE` and `1u << CSK_CHANNEL_BEAM`, and
the default is both.

- The call first lets the work queued on the stream finish. Credits from work on other streams
  are yours to order around it.
- It can run on any thread, during rendering too.
- If `into` has another number of cells, the call fails with `CSK_ERROR_INVALID_ARGUMENT` and
  changes nothing.
- The first `collect` of a guide built on the device makes the copy in CPU memory. If
  that fails with `CSK_ERROR_OUT_OF_MEMORY`, nothing has changed.
- After `CSK_ERROR_DEVICE`, the credits may be lost.

**`Guide::discard()`** sets the GPU guide's credits to zero and adds them nowhere.

**`Guide::update(k)` on a GPU device** folds the credits in after the work queued on the
stream, and then sets them to zero. **`Guide::reset()`** sets them to zero without using them.
Both fail with `CSK_ERROR_INVALID_OPERATION`, changing nothing, in two cases. Either the guide
has no emission tables, or it is a pairs guide without its visibility or without feedback tables
of its cell count. A pairs guide holds its visibility when it was built on the device or
uploaded with `CSK_GPU_GUIDE_VISIBILITY`. An update or reset that fails for another reason
leaves the guide without emission tables.

## Acceleration structures

`PhotonMapDesc::gpu` and `BeamMapDesc::gpu` are a `CSKGpuAccelDesc`.

| Field | Default | Applies to | Meaning |
|---|---|---|---|
| `accel` | `CSK_GPU_ACCEL_NONE` for photons, `CSK_GPU_ACCEL_IAS` for beams | | The kind of structure, see the next table |
| `sbt_offset` | 0 | `IAS` | The SBT offset of the map's instance |
| `visibility_mask` | 0xFF | `IAS` | The visibility mask of the map's instance |
| `geometry_flags` | `CSK_GPU_GEOMETRY_FLAGS_DEFAULT` | `IAS`, `GAS` | The `OptixGeometryFlags` of the build input |
| `compact` | true | `IAS`, `GAS` | Compact the structure after the build, where that makes it smaller |

A field that the map's device does not use is ignored.

| `accel` | What the map holds | Needs an OptiX context |
|---|---|---|
| `CSK_GPU_ACCEL_IAS` | An instance acceleration structure with one instance of the map's GAS | Yes |
| `CSK_GPU_ACCEL_GAS` | The bare geometry acceleration structure, for your own instances | Yes |
| `CSK_GPU_ACCEL_NONE` | The photons and their search tree, as on the CPU | No |

**Choosing.** With `IAS`, the map's handle is ready to trace, and the description sets its SBT
offset and mask. With `GAS`, you trace the bare structure alone, or you place it under
instances of your own. `csk::optix::pick` and `gather` trace `Photons::handle`, so store the
handle you want traced in that member.

**Primitives.** A photon map's GAS has one custom primitive per photon, a box around the
sphere of the photon's radius. The primitive index is the photon's index. The GAS has one SBT
record.

**Build quality.** `PhotonMapDesc::build_quality` and `BeamMapDesc::build_quality` choose
OptiX's build preference.

| `build_quality` | OptiX |
|---|---|
| `CSK_BUILD_QUALITY_HIGH`, the default | `PREFER_FAST_TRACE` |
| `CSK_BUILD_QUALITY_MEDIUM` | No preference |
| `CSK_BUILD_QUALITY_LOW` | `PREFER_FAST_BUILD`, which builds faster |

The setting changes the order in which OptiX visits primitives. Results that depend on that
order, such as which photon a pick chooses, change with it.

**Geometry flags.** The default value stands for
`OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL`. Without that flag OptiX may call the any-hit
program more than once for one primitive, and a lookup would count that photon more than once.
If your own intersection programs do all the work and report nothing, you can set
`OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT`. `find_pairs` and `PhotonMap::pick` refuse a map without
`REQUIRE_SINGLE_ANYHIT_CALL`, and one with `DISABLE_ANYHIT`.

**SBT offset and visibility mask.** OptiX adds the instance's SBT offset to the ray's. The
index of the hit group that a lookup reaches is therefore the instance's offset plus
`Trace::sbt_offset`. A lookup reaches the map only if its ray mask and the instance's mask
share a bit. Under `IAS` the instance is the library's, with the description's offset and
mask, within the limits of OptiX on the device. Under `GAS` the instance is yours. The
library's own `find_pairs` ignores both values.

**Beam maps.** A beam map cuts each beam into pieces, and the pieces are its primitives. Under
`IAS` each piece is an instance of a unit box, following Wald et al. (2020) [Wal20]. If there
are more pieces than an IAS holds instances, or if `visibility_mask` is 0, the IAS holds one
instance of a GAS over the pieces. `BeamMapView::instanced` says which case applies, and
`csk::optix::beam_primitive(view)` returns the primitive in both. With instanced pieces, test
against the world ray, not the object ray.

A beam lookup has no ready-made body, so your programs do the following.

1. The ray generation program traces the camera segment against `BeamMap::handle()` and packs
   the payload itself.
2. The intersection program reads the piece with `csk::optix::beam_primitive(view)` and tests
   it with `view.hit(p, q, h)`. Only after a hit does it read the record of beam
   `view.beam(p)`.
3. It sums through `fixed_sum_payload()` and `set_fixed_sum_payload(sum)`.

A beam that is cut into several pieces counts in one of them. `view` is the map's
[`BeamMapView<R>`](#cskbeammapviewr).

## OptiX program bodies

`optix_programs.h` defines the bodies in namespace `csk::optix`. Your programs call them. They
are device code, compiled by your compiler against your OptiX headers.

**The lookup ray.** A lookup traces one ray from `q.x` along +z over [0, `FLT_MIN`], at time 0,
with `OPTIX_RAY_FLAG_NONE`. Each photon whose sphere holds the point reports a hit. The any-hit
program ignores every hit, so the ray never shortens and traversal visits every box that holds
the point. This is the inverse radius search of Evangelou and co-authors [Eva21], which Kern,
Brüll and Grosch use to collect photons [Kern23 §3.6].

**`Trace`** is the optional last argument of `pick` and `gather`. It holds the lookup ray's
routing, as `optixTrace` takes it.

```cpp
struct Trace {
    uint32_t sbt_offset = 0, sbt_stride = 1, miss = 0, mask = 0xFF;
};
```

### The bodies

`M` is an `optix::Photons<R>`, or any type with its `n`, `handle`, `times`, `header(i)` and
`operator[]`.

| Body | Call it from | What it does |
|---|---|---|
| `pick<H>(m, q, data, weight, trace = {})` | Any program that may call `optixTrace` | Returns a `Picked`: one photon and its scale, as `csk::pick` |
| `photon_intersection<H>(m, kernel, weight, accept = {})` | The intersection program of the pick's hit group | Tests the photon and reports its weight |
| `photon_anyhit<H, S>(seen = {})` | The any-hit program of the pick's hit group | Updates the pick and ignores the hit |
| `photon_intersection_seen<H>(m, kernel, weight, accept = {})` | In place of `photon_intersection`, for a pick that credits a guide | Also reports the photon's weight at its own radius |
| `gather(m, q, visit, trace = {})` | Any program that may call `optixTrace` | Calls `visit(i, weight)` for every photon found, as `csk::gather` |
| `gather_intersection(m, kernel, accept = {})` | The intersection program of the gather's hit group | Tests the photon and reports its weight |
| `gather_anyhit<V>()` | The any-hit program of the gather's hit group | Calls the visitor and ignores the hit |
| `beam_primitive(view)` | A beam map's intersection program | The index of the piece being tested |
| `fixed_sum_payload()`, `set_fixed_sum_payload(sum)` | A beam map's programs | Read and write a `FixedSum<3>` in payload words 0 to 5 |

Your function objects:

| Object | Called as | Must return |
|---|---|---|
| `weight` of a pick | `weight(record, data)` | A float that is positive for every photon that carries flux |
| `accept` of a pick | `accept(i, data)` | False to skip photon `i` |
| `accept` of a gather | `accept(i)` | False to skip photon `i` |
| `seen` | `seen(i, w, data)` | Nothing. `w` is the photon's weight at its own radius. |
| `visit` | `visit(i, w)` | Nothing |

**The data `H`.** A pick carries one value of type `H` from the caller to `weight`, `accept`
and `seen`. The default `H` is `uint32_t`, which travels in a payload word. It can hold, for
example, the index of the one channel that a path follows. `H` is never deduced. To carry
anything else, name the type at the call, as in `pick<Shading>(...)`, and name the same type in
`photon_intersection<Shading>`. Name it in `photon_anyhit<Shading>(seen)` too when that program
takes a `seen`. The value then stays on the caller's stack, and the payload carries its
address. An example is a channel index together with the surface normal at the query, for an
`accept` that rejects photons from the other side of a wall [Kern23 §3.6].

**A pick with `seen`** reaches every photon within its own radius, not only within the radius
that `Query::r` clips it to. `seen` receives each of them. Conty Estevez and Kulla (2020) use
these wider visits to teach the guide what the camera sees [CK20 §6.1], and
[Guided emission](../guides/guiding.md) shows the use. The hit group pairs
`photon_intersection_seen` with `photon_anyhit(seen)`.

**The visitor `V`** of a gather must be a named type, because `gather_anyhit<V>` names it in
another program. It lives on the caller's stack. OptiX calls any-hit programs in no specified
order, so a visitor should not depend on the order. `csk::FixedSum` sums identically in any
order. `csk::KList<K>` keeps at most K of the photons found, chosen uniformly, and replays them
with weights scaled up to compensate [Kern23 §3.8]. It needs `<causticskit/klist.h>`.

```cpp
extern "C" __global__ void __raygen__render() {
    // ... your camera path reaches a matte surface at x ...
    csk::KList<8> list{seed}; // seed: different for every lookup
    csk::optix::gather(params.photons, csk::Query{x}, list, {1, 1, 0, 0xFF});
    list.replay([&](uint32_t i, float w) {
        L = L + beta * bsdf(params.photons[i].dir) * params.photons[i].flux * w;
    });
}

extern "C" __global__ void __intersection__gather() {
    csk::optix::gather_intersection(params.photons, csk::Kernel::Cone);
}
extern "C" __global__ void __anyhit__gather() {
    csk::optix::gather_anyhit<csk::KList<8>>();
}
```

The `Trace` here sends the gather to the hit group at SBT offset 1. A pick with the default
`Trace` uses the hit group at offset 0.

### Payload and attributes

A value that is an address takes two words, low word first.

| Lookup | Words | Contents |
|---|---|---|
| `pick`, `H` = `uint32_t` | 6 | 0 the running sum, 1 the uniform number, 2 the chosen index, 3 `q.r`, 4 `q.time`, 5 the data word |
| `pick<H>`, any other `H` | 7 | 0 to 4 as above, 5 and 6 the address of the `H` |
| `gather` | 2 | 0 and 1 the address of the query and the visitor |
| A beam sum | 6 | A `FixedSum<3>`, two words per channel |

| Program | Reads | Writes |
|---|---|---|
| Caller of `pick` | 0 and 2, after the trace | All, before the trace |
| `photon_intersection`, `photon_intersection_seen` | 3, 4, 5 and, with another `H`, 6 | Attribute 0, and attribute 1 with `seen` |
| `photon_anyhit` | 0, 1, attribute 0, and with `seen` attribute 1 and the data words | 0, 1, 2 |
| Caller of `gather` | Nothing | 0 and 1, before the trace |
| `gather_intersection` | 0, 1 | Attribute 0 |
| `gather_anyhit` | 0, 1, attribute 0 | Nothing |

Attribute 0 is the photon's weight as a float. The intersection programs report at the ray's
`tmax` with hit kind 0.

### What your pipeline provides

- **Primitive types.** Custom primitives: `usesPrimitiveTypeFlags` is 0 or includes
  `OPTIX_PRIMITIVE_TYPE_FLAGS_CUSTOM`.
- **Traversable graph.** `traversableGraphFlags` that allow the handle you trace. For an `IAS`
  map that is single-level instancing. For a `GAS` map traced alone it is a single GAS.
- **Payload.** `numPayloadValues` at least the lookup's words. With payload types, where
  `numPayloadValues` is 0, a type whose semantics allow the reads and writes in the table
  above.
- **Attributes.** `numAttributeValues` at least 1, or 2 with `photon_intersection_seen`.
  OptiX's minimum of 2 covers both.
- **Hit groups.** One per kind of lookup, with its intersection and any-hit programs, at the
  SBT index given under [Acceleration structures](#acceleration-structures). The lookups need
  no closest-hit program, because every hit is ignored.
- **A miss program** at index `Trace::miss`. It can be empty.
- **Trace depth.** `maxTraceDepth` of 2 if a closest-hit program does the lookup.

Direct callables cannot call `optixTrace`. Code that shades there uses the tree walk through
`PhotonMap::view<R>()`, or the batched calls.

## Batched calls

### Queries

`csk::GpuQueries` describes points in the map's device's memory.

| Field | Meaning |
|---|---|
| `x`, `x_stride` | `count` positions of three floats each |
| `r`, `r_stride` | Null, or one radius per query. A positive radius clips each photon's radius, as `Query::r`. |
| `time`, `time_stride` | Null, or one camera time per query. A negative time means none. |
| `count` | The number of queries |

A stride is in bytes. A stride of 0 means the size of the item. Every pointer and stride is a
multiple of 4, and an `x_stride` other than 0 is at least 12.

`csk::GpuQueries(store.arrays())` makes queries of a GPU store's photons. The positions are the
photons', and each radius is the photon's `Deposit::radius`, where 0 means no clip.

`csk::GpuRayQueries(rays, n)` describes `n` camera segments, an array of `csk::RayQuery`. Its
`stride` field defaults to the size of a `RayQuery`. `csk::GpuBeamQueries` describes
`beam::Query` windows through its fields `queries`, `stride` and `count`.

### `find_pairs`

| Call | Finds every pair that | Weigh a pair with |
|---|---|---|
| `PhotonMap::find_pairs(GpuQueries, pairs, use)` | `csk::gather` visits | `csk::kernel` and `csk::time_kernel` |
| `PhotonMap::find_pairs(GpuRayQueries, pairs, use)` | `csk::gather_ray` visits | `csk::ray_visit(view, deposit, query, kernel)` |
| `BeamMap::find_pairs(GpuBeamQueries, pairs, use)` | `BeamMap::gather` visits for a camera window | `BeamMapView::visit(beam, query, hit)` |
| `BeamMap::find_pairs(GpuQueries, pairs, use)` | `BeamMap::gather` visits for a point | `BeamMapView::visit(beam, query, hit)` |

- `csk::GpuPairs(device, capacity = 0)` is the buffer that receives the pairs. Finds grow it.
- A find works in batches of consecutive queries. For each batch that found at least one pair,
  it calls `use(first, last)` on the calling thread. `GpuPairs::view()` then holds the pairs of
  queries `first` to `last` − 1. `use` queues device work that reads them on the device's
  stream.
- A batch without pairs gets no call, and neither does any batch of an empty map. Do not rely
  on `use` to visit every query.
- A batch whose pairs outgrow the buffer grows it and is searched again. A batch that memory
  refuses is halved, and the buffer keeps the smaller batch size for later finds.
- The pairs are the ones the matching CPU lookup visits. They carry no weight.
- Under `NONE` the find walks the search tree. Under `IAS` or `GAS` it uses an OptiX module of the
  library's own.
- Your queries need no spatial order.
- `csk::ray_visit` returns a `RayVisit{t, r, w}`. `w` is the weight that `csk::gather_ray`
  passes to its visitor, or 0 where it visits nothing. Overloads take a `PhotonMapView<R>` or
  an `optix::Photons<R>`.
- `BeamMapView::visit` fills the hit and returns the time weight, or 0 where the query misses
  the beam.

The kernel below is complete. It weighs the pairs of a point find, for a `NONE` map and an
array of `csk::Query` as the queries. The find must receive the same `r` and `time` arrays
that the kernel reads.

```cpp
__global__ void weigh(csk::PairsView found, csk::PhotonMapView<csk::RgbPhoton> photons,
                      csk::Query const* queries, Sum* sums) {
    uint32_t const k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= found.count)
        return;
    uint32_t const q = found.query(k), i = found.deposit(k);
    csk::PhotonBall const p = photons.balls[i];
    float const r = csk::kernel_radius(p.radius, queries[q].r);
    float const d2 = csk::length_squared(p.pos - queries[q].x);
    float const w = csk::kernel(csk::Kernel::Cone, 1.0f, d2, r);
    // Add BSDF × photons[i].flux × w to sums[q], your type. Pairs of one query run on
    // several threads, so add atomically.
}
```

For a map with an OptiX structure, pass `map.photons<R>()` and read the radius and the position
from `photons.header(i)`. On a timed map, multiply the weight by `csk::time_kernel`.

### `pick`

`PhotonMap::pick(queries, desc, guide = nullptr)` picks one photon for each query, as
`csk::pick` does. `csk::GpuPickDesc` holds the arrays, all in the map's device's memory.

```cpp
csk::GpuPickDesc pd;
pd.energy = {offsetof(csk::RgbPhoton, flux), 3, {0.2126f, 0.7152f, 0.0722f}};
pd.u = &queries->u; // here the uniform numbers sit in an array of csk::Query
pd.u_stride = sizeof(csk::Query);
pd.index = index;
pd.scale = scale;
if (!map.pick(q, pd))
    return util::fail(gpu);
shade<<<grid, block>>>(map.records<csk::RgbPhoton>(), index, scale, n); // your kernel
```

Your `shade` kernel adds BSDF × `records[index[i]].flux` × `scale[i]` for each query `i` that
picked a photon.

| Field | Default | Meaning |
|---|---|---|
| `kernel` | `CSK_KERNEL_UNIFORM` | Or `CSK_KERNEL_CONE` |
| `energy` | | The weight of a photon, a `CSKRecordEnergy{offset, channels, coeffs[4]}`. The weight is the sum over c below `channels` of `coeffs[c]` times the float at byte `offset` + 4c of the record. `channels` is 1 to 4. |
| `u`, `u_stride` | | In: one uniform number in [0, 1) per query |
| `index`, `index_stride` | | Out: the photon picked, or 0xFFFFFFFF |
| `scale`, `scale_stride` | | Out: its scale, as `Picked::scale`, or 0 |
| `credit`, `credit_stride` | null | In: one factor per query, for guide credits |
| `guide_offset` | 0 | The byte offset in the record of the `uint32_t` that names the photon's guide cell |
| `count` | null | Null, or a device pointer to a count. Queries from `*count` on pick nothing. |

Strides follow the rule for queries.

- The call queues its work and returns. The map, the guide and every array must stay alive
  until that work has run.
- Any thread can call it, and picks on one map can overlap.
- `CSK_KERNEL_UNIFORM` is the pick of [CK20 §6.1] and the more efficient kernel for picks.
- With `credit` and a guide, each query credits every photon within the photon's own radius.
  The credit is the query's factor times the photon's weight there, added to the surface
  feedback cell that the photon's record names [CK20 §5].
- A record with more than 4 spectral samples cannot be weighed by `energy`. Use `csk::pick` or
  `csk::optix::pick` with a weight over all samples. A weight that ignores some samples biases
  the pick.

## Kernels on each route

| Route | Kernels |
|---|---|
| Tree walk in device code: `csk::gather`, `csk::pick`, `csk::gather_ray` | `Kernel::Cone`, `Kernel::Uniform`, `Kernel::Biweight` |
| OptiX bodies: `photon_intersection`, `gather_intersection` | The same three |
| `PhotonMap::pick` | `CSK_KERNEL_UNIFORM`, `CSK_KERNEL_CONE`. There is no biweight. |
| `find_pairs` | The pairs do not depend on the kernel. Your kernel over the pairs applies any of the three. |
| Time, on every route | The box kernel of `csk::time_kernel` |

`csk::gather_knn` is CPU code only.

## Limits

| Limit | Value |
|---|---|
| Neighbours of `Radius::knn` in a device build, or with a `knn_device` | At most 64 |
| `DepositsDesc::slots` | 1 to `INT_MAX` |
| `DepositsDesc::capacity` | At most 2³² − 1 |
| Photons in a CPU or `NONE` map, or in a device build with `Radius::knn` | At most 2²⁷, about 134 million |
| Pieces that a `NONE` beam map cuts its beams into | At most 2²⁷ |
| Alignment of a record in a GPU map | At most 8 bytes |
| Pointers and strides of queries and pick arrays | Multiples of 4 |
| Channels of `CSKRecordEnergy` | 1 to 4 |
| Radius of a timed store | `Radius::knn` only |
| `gather_knn` | CPU only |
| `BeamSlots::append` | CUDA device code only |

**A `Radius::per_query()` map** has no radius of its own in any photon, so the library cannot
put a box around each photon. Under `IAS` and `GAS` such a map therefore has no acceleration
structure.

| Call on a per-query map | `NONE` | `IAS` or `GAS` |
|---|---|---|
| `view<R>()` and the tree walk | Works, with a finite positive `Query::r` | Empty view |
| `photons<R>()`, `handle()` | Empty, 0 | Empty, 0 |
| `records<R>()` | Works | Works |
| `find_pairs(GpuQueries)` | Works | Works. Each batch builds a structure over its queries and traces the photons against it. |
| `find_pairs(GpuRayQueries)` | Works | Fails with `CSK_ERROR_UNSUPPORTED` |
| `pick` without credits | Works | Fails unless the map is empty |
| `pick` with credits | Fails with `CSK_ERROR_UNSUPPORTED` | Fails with `CSK_ERROR_UNSUPPORTED` |

## Floating point

[Determinism](determinism.md) states what is reproducible. Four rules affect the code you write.

- **Any-hit order.** OptiX calls any-hit programs in no specified order. Sum a gather's visits
  with `csk::FixedSum` if you need the same bits on every run. A pick's chosen photon follows
  the order. Its distribution does not.
- **Contraction.** Code compiled without fused multiply-add, with nvcc's `-fmad=false`, finds
  the photons that the CPU finds. With contraction or fast math, a photon whose distance is
  within rounding of its radius can fall on either side.
- **Rays.** `csk::gather_ray` and `csk::ray_visit` need IEEE comparisons and correctly rounded
  division. Do not compile them with `--use_fast_math`. Compiled with `-fmad=false`,
  `ray_visit` repeats the find's own test bit for bit, so a photon at the end of a segment
  counts once.
- **64-bit integers in OptiX programs.** In your own programs, convert a float to an integer
  of at most 32 bits, because OptiX 9.1 at its default optimisation level miscompiled the
  conversion to a 64-bit integer. `csk::FixedSum` and `csk::guide::credit` avoid it.
