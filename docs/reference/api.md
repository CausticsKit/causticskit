# API reference

This page lists every public type and function of the CPU library, and the GPU names, whose
details are in the [GPU reference](gpu.md). Each entry gives the signature or the fields, what
the name does, and the rules you must follow when you use it. The page is for looking things
up. To learn the library, start with
[How CausticsKit fits in your renderer](../concepts/overview.md) and the
[tutorial](../tutorials/path-tracer.md).

## How to read this page

- The sections follow the order in which a renderer meets the names. Each section says which
  header declares its names and which guide teaches them.
- Every C++ name is in namespace `csk`. A name that starts with `CSK` or `csk` and has no
  namespace belongs to the C API.
- One include brings in everything on this page except the OptiX program bodies.

  ```cpp
  #include <causticskit/causticskit.hpp>
  ```

- Signatures are shown without `inline` and without `CSK_HD`. `CSK_HD` marks a function that
  also compiles as CUDA device code. Almost every function of the core headers has it. The
  exception that matters is `gather_knn`, which runs on the CPU only.
- Comments in the headers call your renderer "the host".
- Names in namespace `csk::detail` are the library's own and are not listed here. Fields whose
  names start with `csk_` are reserved for the library.
- A citation such as `[CK20 §4.1]` is a key of the [references](references.md) page.
- The [glossary](../concepts/glossary.md) defines the terms.

## Contents

- [Headers](#headers)
- [Rules that apply everywhere](#rules-that-apply-everywhere)
- [Devices](#devices): `Device`, `DeviceDesc`, callbacks, errors, statistics, the memory budget
- [Stores](#stores): `PhotonDeposits`, `DepositsDesc`, `Block`, `Deposit`, `PhotonHeader`
- [Records](#records): `RgbPhoton`, the spectral records, the beam records, `kNone`, luminance
  weights, `HgMedium`, `hg_phase`
- [Photon maps](#photon-maps): `PhotonMap`, `PhotonMapDesc`, `Radius`, `run_passes`,
  `PhotonMapView`
- [Lookups](#lookups): `Query`, `Kernel`, `gather`, `pick`, `Picked`, `gather_knn`,
  `HeapEntry`, `RayQuery`, `gather_ray`, `ray_visit`, `RayVisit`, `AcceptAll`, `KList`
- [Radius helpers](#radius-helpers): `radius::global`, `PixelState`, `sppm_update`
- [Photon walk helpers](#photon-walk-helpers): `roulette_survival`, `adjoint_shading_factor`,
  `adjoint_refraction_scale`
- [MIS weights](#mis-weights): `mis::light_weight`, `mis::photon_weight`, `mis::pl`,
  `mis::Chain`, `mis::receiver`, `mis::scatter`
- [Guiding](#guiding): `Guide`, `GuideDesc`, `guide::sample`, `guide::aim`,
  `guide::sphere_solid_angle`, `guide::ck20_prior`, `guide::credit`, `guide::quantize`
- [Photon beams](#photon-beams): `BeamDeposits`, `BeamMap`, `beam::Query`, `beam::Hit`,
  `beam::PointHit`, `beam::valid`, `beam::width`, `beam::cull_distance`, `FixedSum`
- [Culling](#culling): `CullMask`, `CullMaskView`
- [Motion blur](#motion-blur): `PhotonTime`, `time_kernel`
- [Math types](#math-types): `Vec3f`, `Vec2f`, `Spectrum`, `Frame`
- [GPU entry points](#gpu-entry-points)
- [The C API](#the-c-api)
- [Version and namespace macros](#version-and-namespace-macros)

## Headers

All headers are in `include/causticskit/`.

| Header | What it declares |
|---|---|
| `causticskit.hpp` | The C++ classes: `Device`, `PhotonDeposits`, `BeamDeposits`, `PhotonMap`, `BeamMap`, `Guide`, `CullMask`, `Radius` and the descriptors. It includes `causticskit.h` and `core.h`. |
| `causticskit.h` | The C API (C99), which the C++ classes wrap. The descriptors' fields, the enums and the callback types are declared here. |
| `core.h` | Includes every core header below. The core is header-only C++17. |
| `photon.h` | `Deposit`, `PhotonHeader`, `PhotonBall`, `PhotonNode`, `PhotonTime`, `Kernel`, `Query`, `RayQuery`, `PhotonMapView` and the lookups. |
| `records.h` | Ready-made records, luminance weights and the medium functor `HgMedium`. |
| `radius.h` | `radius::global`, `radius::PixelState`, `radius::sppm_update`. |
| `walk.h` | Helpers for your photon walk. |
| `mis.h` | Weights that combine photons with path tracing. |
| `guide.h` | Sampling from a guide and crediting it. |
| `beam.h` | Photon beam geometry, `BeamMapView` and `FixedSum`. |
| `cull.h` | `CullMaskView`. |
| `klist.h` | `KList`. |
| `math.h` | `Vec2`, `Vec3`, `Spectrum`, `Frame`, `pi`. |
| `gpu.h` | The views that your GPU device code reads and writes. |
| `optix_programs.h` | Bodies for your OptiX programs. Device code only. No other header includes it. |
| `common.h`, `config.h` | Macros. `config.h` is generated when the library is built. |

## Rules that apply everywhere

These rules come from the head of `causticskit.h`. The sections below do not repeat them.

**Handles.** `Device`, `PhotonDeposits`, `BeamDeposits`, `PhotonMap`, `BeamMap`, `Guide`,
`CullMask` and `GpuPairs` are reference-counted handles. A copy refers to the same object. A
default-constructed handle is empty and converts to `false`. `get()` returns the C handle. Every
object keeps its device alive.

**Failure.** Nothing throws. A method that returns `bool` returns `false` when it fails, and the
object's device then holds the error. Read it with `Device::error`.

**Threads.** While you render, any thread may push deposits, credit a guide and run lookups.
Builds, clears, guide updates and guide resets run between passes, while no other thread uses
the object.

**Views.** A view is a small struct of pointers into an object's memory. It does not keep the
object alive. The entry of each view says which calls make it invalid.

**Floating point.** The library's own CPU tasks run with flush-to-zero and denormals-are-zero.
Lookups are templates compiled into your code, so they run in the floating-point mode of the
thread that calls them. [Determinism](determinism.md) explains what follows from this.

## Devices

Declared in `causticskit.hpp` (`Device`, `DeviceDesc`) and `causticskit.h` (fields, enums,
callback types). Taught in [Threads, memory and errors](../guides/threads-memory-errors.md).

A device owns what the other objects share, namely the worker threads, the memory budget and the
error state. Make one and keep it for as long as your renderer runs.

```cpp
struct DeviceDesc : CSKDeviceDesc {
    DeviceDesc();                       // every field at its default
    static DeviceDesc defaults();
};

class Device {
  public:
    Device();                                                    // an empty handle
    explicit Device(DeviceDesc const& desc);                     // a CPU device
    explicit Device(CSKGpuDeviceDesc const& desc);               // a GPU device
    Device(Device const& parent, CSKGpuDeviceDesc const& desc);  // a GPU device with a CPU parent

    CSKError error(std::string* message = nullptr) const;
    bool supports(char const* feature) const;
    bool set_memory_budget(int64_t bytes);
    double stat(char const* name) const;
};
```

If the device cannot be created, the handle is empty and converts to `false`. The reason is then
available from an empty handle, as `csk::Device().error(&message)`. The two GPU constructors are
covered under [GPU entry points](#gpu-entry-points).

### `DeviceDesc`

| Field | Type | Default | Meaning |
|---|---|---|---|
| `size` | `uint32_t` | `sizeof(CSKDeviceDesc)` | Set by the constructor. Leave it as it is. |
| `view_version` | `uint32_t` | `CSK_VIEW_VERSION` | Set by the constructor. The device compares it with the library's own when it is created, which catches headers from another version. |
| `threads` | `uint32_t` | 0 | The most worker threads that the default task backend uses, at most `INT_MAX`. 0 means all. |
| `memory_budget` | `int64_t` | `CSK_MEMORY_BUDGET_AUTO` | See [The memory budget](#the-memory-budget). |
| `error`, `error_user` | `CSKErrorFunction`, `void*` | null | A function that the device reports errors and warnings to, and the pointer it passes back to you. |
| `memory`, `memory_user` | `CSKMemoryFunction`, `void*` | null | A function that sees every allocation and release and can refuse an allocation. |
| `dispatch`, `dispatch_user` | `CSKDispatchFunction`, `void*` | null | Your own task system. Null selects the default backend. In a library built with `CAUSTICSKIT_TASKING=HOST`, a null `dispatch` runs everything on the calling thread. |

### Callback types

```cpp
typedef void (*CSKErrorFunction)(void* user, CSKError code, CSKSeverity severity,
                                 const char* message);
typedef bool (*CSKMemoryFunction)(void* user, int64_t bytes, bool post);
typedef void (*CSKTaskFunction)(void* task_user, uint32_t index);
typedef void (*CSKDispatchFunction)(void* user, uint32_t count, CSKTaskFunction task,
                                    void* task_user);
```

- All of them may run on several threads at once, and none may throw.
- The memory function receives `bytes > 0` with `post == false` before an allocation. Return
  `false` to refuse it. It receives `bytes < 0` with `post == true` after a release.
- The dispatch function must call `task(task_user, i)` once for every `i` below `count`, on any
  threads, and return when all calls have returned. The library never depends on the order.
- A beam map builds its tree on Embree's own threads, whatever `dispatch` is. To limit those
  threads, give the beam map an Embree device of your own (`BeamMapDesc::rtc_device`).

`CSKSeverity` has two values.

| Value | Meaning |
|---|---|
| `CSK_SEVERITY_ERROR` | An error. Its value is 0. |
| `CSK_SEVERITY_WARNING` | A warning. Examples are a `run_passes` range that did not fit and is traced again, and a GPU that fails to find `Radius::knn` radii, which the CPU then finds. |

A warning that the library recovers from by itself goes to the error function only. It does not
set the error that `Device::error` returns. One call fails with a warning. A GPU beam store's
`compact` past its slots returns `false` and sets `CSK_ERROR_CAPACITY`, like any failed call
([GPU reference](gpu.md#stores-on-a-gpu-device)).

### Errors

`error` returns the first error on this device since the calling thread last asked, and clears
it. Each thread has its own error. If you pass `message`, it receives the error's text. On an
empty handle, `error` returns the reason the calling thread's last device creation failed.

The examples report an error with this function from `examples/util.h`.

```cpp
inline int fail(csk::Device const& d) {
    std::string m;
    d.error(&m);
    std::fprintf(stderr, "%s\n", m.c_str());
    return 1;
}
```

| `CSKError` | Meaning |
|---|---|
| `CSK_ERROR_NONE` | No error. Its value is 0. |
| `CSK_ERROR_UNKNOWN` | An error of no other kind. |
| `CSK_ERROR_INVALID_ARGUMENT` | An argument was refused. |
| `CSK_ERROR_INVALID_OPERATION` | The call does not apply to this kind of device, or to the object's present state. |
| `CSK_ERROR_OUT_OF_MEMORY` | The budget, the memory callback or the allocator refused. |
| `CSK_ERROR_CAPACITY` | A store outgrew its capacity, or a map outgrew the limit of its structure. |
| `CSK_ERROR_UNSUPPORTED` | The feature is not in this build, or this version refuses the combination. |
| `CSK_ERROR_VERSION_MISMATCH` | Your headers' view layout, or your OptiX version, differs from the library's. |
| `CSK_ERROR_DEVICE` | A CUDA or OptiX call failed. The message names it. |

### Features

`supports` says whether this build of the library has a feature.

| Feature | True when |
|---|---|
| `"beams"` | Photon beams are built in (`CAUSTICSKIT_ENABLE_BEAMS`). |
| `"gpu"` | The GPU runtime is built in (`CAUSTICSKIT_ENABLE_GPU`). |
| `"tbb"` | The default task backend is oneTBB (`CAUSTICSKIT_TASKING=TBB`). |

### Statistics

`stat` returns a counter by name, or 0 for a name the library does not know. The first two
names give the present state. The others are sums over the life of the device. Every counter
but the first two counts CPU objects only.

| Name | Value |
|---|---|
| `"memory.bytes"` | Bytes the device counts as held now. |
| `"memory.budget"` | The budget in bytes. 0 means no limit. |
| `"device.dispatches"` | Parallel loops the device has handed to its task backend. Small builds run on the calling thread and add none. |
| `"deposits.failed"` | Times a store has failed. |
| `"photon_map.deposits"` | Deposits that photon map builds have taken. |
| `"photon_map.build_seconds"` | Seconds spent in photon map builds. |
| `"photon_map.<phase>_seconds"` | Seconds spent in one phase of those builds. The phases are `take`, `sort`, `payload`, `tree`, `radius` and `refit`. |
| `"beam_map.beams"`, `"beam_map.pieces"` | Beams that beam map builds have taken, and the pieces the builds cut them into. |
| `"beam_map.build_seconds"`, `"guide.build_seconds"` | Seconds spent in beam map builds and in guide builds. |

### The memory budget

Every store, map, guide and mask reserves its memory against the budget of its device. A
reservation that does not fit fails with `CSK_ERROR_OUT_OF_MEMORY`.

| `memory_budget` | Meaning |
|---|---|
| `CSK_MEMORY_BUDGET_AUTO` (−1, the default) | The library chooses. On a CPU device the budget is the machine's physical memory, or 1 GiB where the library cannot read it. A GPU device takes the free device memory less a reserve ([GPU reference](gpu.md)). |
| 0 | No limit. |
| A positive number | That many bytes. |

`set_memory_budget` takes the same values and may be called from any thread. It applies to later
reservations. Memory that objects already hold stays held.

## Stores

Declared in `causticskit.hpp` (`PhotonDeposits`, `DepositsDesc`, `Block`) and `photon.h`
(`Deposit`, `PhotonHeader`). Taught in the [tutorial](../tutorials/path-tracer.md) and in
[Threads, memory and errors](../guides/threads-memory-errors.md).

A store holds the photons of one pass while you trace them. Each stored photon is a *deposit*.
It has a position, which the library reads, and a *record* `R`, which the library copies as
bytes and never reads.

```cpp
struct DepositsDesc {
    bool timed = false;
    int64_t capacity = 0;
    uint32_t slots = 0;
};

template <class R> class PhotonDeposits {
  public:
    PhotonDeposits();                                            // an empty handle
    explicit PhotonDeposits(Device const& device, DepositsDesc const& desc = {});

    Block block(uint32_t b) const;
    bool clear();
    int64_t count() const;
    int64_t capacity() const;
    bool failed() const;
};
```

**The record type.** `R` must be trivially copyable and must need no more alignment than
`std::max_align_t`. The class checks both when it compiles. A record that goes into a GPU map
must also need no more than 8 bytes of alignment. [Records](#records) lists the ready-made
types.

### `DepositsDesc`

| Field | Default | Meaning |
|---|---|---|
| `timed` | `false` | Every deposit carries a `PhotonTime` ([Motion blur](#motion-blur)). |
| `capacity` | 0 | The most deposits the store holds. A GPU store holds at most 2³² − 1. With 0, a CPU store derives its capacity from the room left in the memory budget. It counts three times the size of a deposit (its header, its record, and 8 bytes if timed), which is what a deposit needs at the peak of its build. With 0, a GPU store's capacity is `slots`. |
| `slots` | 0 | GPU stores only ([GPU entry points](#gpu-entry-points)). |

### `Block`

```cpp
class Block {                                   // PhotonDeposits<R>::Block
  public:
    void push(Deposit const& deposit, R const& record, PhotonTime time = {});
    bool flush();
    ~Block();                                   // flushes
};
```

`store.block(b)` returns block number `b` of a CPU store. A block buffers the deposits you push
and appends them to the store in batches. `flush` appends what is buffered, and returns
`false` if that append fails. With nothing buffered it returns `true`, also on a failed store,
so test `store.failed()` once your blocks are flushed. A block can be move-constructed, but
not copied or assigned.

Rules:

- Use one block for each parallel task. Any thread may fill a block, but only one thread at a
  time.
- Flush or destroy every block before you build. A build does not take deposits that a block
  still buffers.
- A build takes the blocks in the order of their numbers. Give each block the same photons on
  every run if you want identical maps ([Determinism](determinism.md)).
- The library drops a deposit whose position is not finite. In a timed store it also drops a
  deposit whose `t` or `h` is not finite.
- The store ignores `time` unless it is timed.

### `Deposit` and `PhotonHeader`

```cpp
struct Deposit {
    Vec3f pos;
    float radius = 0.0f;
    uint16_t host_bits = 0;
};
```

`Deposit` is what you push. In the usual call, `block.push({position}, record)`, the first pair
of braces is a `Deposit` with only its position set.

| Field | Meaning |
|---|---|
| `pos` | Where the photon landed. |
| `radius` | The photon's own radius, for a map built with `Radius::deposited()`. On a GPU it is also the clip radius when the store serves as a batch of queries. Otherwise leave it 0. |
| `host_bits` | 16 bits for your renderer's own use. Read them back with `PhotonMapView::host_bits(i)`. |

```cpp
struct PhotonHeader {
    Vec3f pos;
    float radius = 0.0f;
    uint16_t csk_reserved[3] = {};
    uint16_t host_bits = 0;
};
```

`PhotonHeader` is the 24-byte form in which a store keeps a deposit. Your records are in a
separate array in the same order. Only GPU code reads headers, from a store's slots and arrays
and from a map with an acceleration structure ([GPU reference](gpu.md#layouts)).

### Other members

| Member | What it does |
|---|---|
| `bool clear()` | Empties the store and ends a failure. |
| `int64_t count() const` | The deposits the store holds. |
| `int64_t capacity() const` | The capacity from the descriptor, or the one the library derived. `INT64_MAX` if there is no limit. |
| `bool failed() const` | Whether the store has failed. |

**When a store is full.** A store that passes its capacity or the memory budget fails as a
whole. The append that fails sets the error on the device. Later pushes are dropped without a
new error. The store stays failed until a build or `clear()` takes it. A build of a failed store
fails with the store's error and empties the store.

After `CSK_ERROR_CAPACITY`, retry with fewer photons. If you emitted n photons and tried to push
m deposits, n × `capacity()` / m photons fit. The store does not count the deposits it dropped,
so your renderer must count m itself.

## Records

Declared in `records.h`. Taught in the [tutorial](../tutorials/path-tracer.md),
[Spectral rendering](../guides/spectral.md) and [Volumes](../guides/volumes.md).

A record is the data you keep with each photon. Any plain struct of your own works. These
ready-made records save you from writing one.

### Photon records

```cpp
template <class S> struct BasicPhoton {
    Vec3f dir;
    S flux;
    uint32_t guide = kNone;
    float light_pdf = 0.0f;
};
using RgbPhoton = BasicPhoton<Vec3f>;
template <std::size_t N> using SpectralPassPhoton = BasicPhoton<Spectrum<N>>;

template <std::size_t N> struct SpectralPhoton {
    Vec3f dir;
    Spectrum<N> flux;
    float lambda[N] = {};
    uint32_t guide = kNone;
    float light_pdf = 0.0f;
};
```

| Field | Meaning |
|---|---|
| `dir` | The direction the photon arrived from. It points away from the surface, so a photon that travels along `d` stores `-d`. |
| `flux` | The photon's flux ([Conventions](conventions.md#a-photons-flux)). |
| `guide` | The guide cell the photon came from (`guide::Sample::id`), for crediting. `kNone` if there is none. |
| `light_pdf` | The `pl` of the [MIS weights](#mis-weights), from `mis::pl`. |
| `lambda` | `SpectralPhoton` only. The photon's own wavelengths. |

| Record | Use it when |
|---|---|
| `RgbPhoton` | You render in RGB. |
| `SpectralPassPhoton<N>` | Every photon and every camera path of a pass carries the same `N` wavelengths, which your renderer keeps. |
| `SpectralPhoton<N>` | Each photon samples its own `N` wavelengths, apart from the camera paths. |

`kNone` is the constant `0xFFFFFFFF`, declared in `photon.h`. The library uses it wherever an
index means "none".

### Beam records

```cpp
template <class S> struct BasicBeam {
    S flux;
    S sigma_t;
    uint32_t guide = kNone;
    float light_pdf = 0.0f;
};
using RgbBeam = BasicBeam<Vec3f>;
template <std::size_t N> using SpectralPassBeam = BasicBeam<Spectrum<N>>;

template <std::size_t N> struct SpectralBeam {
    Spectrum<N> flux;
    Spectrum<N> sigma_t;
    float lambda[N] = {};
    uint32_t guide = kNone;
    float light_pdf = 0.0f;
};
```

A beam record holds the flux that enters the photon beam at its start and the medium's
extinction coefficient `sigma_t` along it. The other fields are as in the photon records.

### Luminance weights

```cpp
template <class S> struct BasicLuminance {
    S w;
    float operator()(S const& c) const;          // dot(w, c)
};
using Luminance = BasicLuminance<Vec3f>;

template <class R> struct RecordLuminance {
    BasicLuminance<decltype(R::flux)> lum;
    template <class... H> float operator()(R const& r, H const&...) const;   // lum(r.flux)
};

template <class R> struct FluxLuminance {
    PhotonMapView<R> m;
    BasicLuminance<decltype(R::flux)> lum;
    float operator()(uint32_t i) const;          // the luminance of photon i's flux
};
```

The library assumes no colour space. `BasicLuminance::w` holds your weights from channels to
luminance, such as `csk::Luminance{{0.2126f, 0.7152f, 0.0722f}}` for Rec. 709 RGB.
`FluxLuminance` is a ready-made `weight` for `csk::pick`. `RecordLuminance` is the same for the
GPU pick in `optix_programs.h`.

Rules:

- A pick's weight must be positive wherever the flux is not zero. With spectral records, give a
  weight to every sample.
- If each photon has its own wavelengths, fixed weights such as the mean still pick without
  bias. For a true luminance at each photon's wavelengths, write your own callable.

### The medium functor

```cpp
float hg_phase(float g, Vec3f wi, Vec3f wo);

template <class S> struct BasicHgMedium {
    S sigma_s, sigma_t;
    float g = 0.0f;
    float sigma_cull = 0.0f;

    S operator()(BasicBeam<S> const& b, beam::Hit const& h, beam::Query const& q) const;
    S operator()(BasicPhoton<S> const& p, float t, RayQuery const& q) const;
};
using HgMedium = BasicHgMedium<Vec3f>;
```

`hg_phase` is the Henyey-Greenstein phase function with asymmetry `g`. Both directions point
away from the scatter point. The function treats `|g|` below 0.001 as 0 and limits `|g|` to
0.999.

`HgMedium` computes what one photon beam or one volume photon adds to a camera ray in a
homogeneous medium with that phase function. A *volume photon* is a photon stored at a point
where it collides with a medium. The literature also calls it a photon point.

| Call | Returns | Multiply by |
|---|---|---|
| `medium(beam_record, hit, query)` | flux × `sigma_s` × transmittance along the beam and along the camera ray × phase × `hit.k` / `hit.sin_theta` | The `time_weight` that the beam gather passes to your function. |
| `medium(photon_record, t, ray_query)` | flux × `sigma_s` × exp(−`sigma_t` × (`t` − `ray_query.t0`)) × phase | The weight `w` that `gather_ray` passes to your function. |

Rules:

- `sigma_cull` applies to photon beams only. Set it to the rate you passed to
  `beam::cull_distance`, so that the functor divides out the chance that the camera ray reached
  the beam. Leave it 0 otherwise.
- The second form covers the camera ray from `t0` on. The transmittance from the camera to `t0`
  is yours to apply.
- A volume photon's record must hold the flux divided by the density at which your walk
  deposits ([Conventions](conventions.md#volume-photons)).
- A medium that varies in space needs your own functor.

## Photon maps

Declared in `causticskit.hpp` (`PhotonMap`, `PhotonMapDesc`, `Radius`), `causticskit.h` (fields
and enums) and `photon.h` (`PhotonMapView`). Taught in the
[tutorial](../tutorials/path-tracer.md) and in [Choosing a radius](../guides/radius.md).

A photon map is the search structure over one pass of photons. Its build moves the deposits out
of a store, sorts them into a search tree and gives each photon a radius.

```cpp
struct PhotonMapDesc : CSKPhotonMapDesc {
    PhotonMapDesc();                    // every field at its default
};

class PhotonMap {
  public:
    PhotonMap();                                                 // an empty handle
    explicit PhotonMap(Device const& device, PhotonMapDesc const& desc = {});

    template <class R> bool build(PhotonDeposits<R> const& store, Radius const& radius);
    template <class R, class T, class U>
    bool run_passes(PhotonDeposits<R> const& store, uint64_t count, Radius const& radius,
                    T&& trace, U&& use);
    void clear();

    template <class R> PhotonMapView<R> view() const;
    template <class R> Records<R> records() const;
    uint32_t size() const;
    uint32_t generation() const;
};
```

The members that exist only for GPU maps are listed under
[GPU entry points](#gpu-entry-points).

### `PhotonMapDesc`

The library ignores a field that the map's device does not use.

| Field | Type | Default | Meaning |
|---|---|---|---|
| `size` | `uint32_t` | `sizeof(CSKPhotonMapDesc)` | Set by the constructor. Leave it as it is. |
| `knn_device` | `CSKDevice` | null | For a CPU map. A GPU device that finds the `Radius::knn` radii, for at most 64 neighbours. Pass `gpu.get()`. The map keeps that device alive, so the CUDA objects you gave the device must outlive the map. If the GPU fails, the library warns and finds the radii on the CPU. |
| `build_quality` | `CSKBuildQuality` | `CSK_BUILD_QUALITY_HIGH` | For a GPU map. |
| `gpu` | `CSKGpuAccelDesc` | no OptiX structure | For a GPU map. Its [acceleration structure](gpu.md#acceleration-structures). |

### `build`

```cpp
template <class R> bool build(PhotonDeposits<R> const& store, Radius const& radius);
```

`build` takes every deposit of `store`, which leaves the store empty, and replaces whatever the
map held. On failure it returns `false`, the map is empty, and the device holds the error.

Rules:

- The store must belong to the map's device.
- Flush or destroy every block first.
- No lookup may read the map during the build. Views taken before the build are invalid after
  it.
- A timed store takes `Radius::knn` only. Another policy fails with `CSK_ERROR_UNSUPPORTED`.
- A build that refuses its arguments leaves the store as it was. A build of a failed store
  empties the store.
- After `CSK_ERROR_CAPACITY` or `CSK_ERROR_OUT_OF_MEMORY`, build over fewer photons.
  `run_passes` does this for you, except with `Radius::knn`.

A CPU build keeps the map's memory for the next build. A failed build frees it, as `clear`
does. The [GPU reference](gpu.md#building-on-a-gpu-device) says what a GPU map keeps.

### `Radius`

```cpp
struct Radius {
    CSKRadiusDesc desc;

    Radius();                           // the same as Radius::knn()
    static Radius knn(uint32_t np = 16, float max_radius = 3.40282347e38f);
    static Radius global(float r0, float alpha, uint32_t pass, uint32_t dims = 2);
    static Radius per_query();
    static Radius deposited();
};
```

A `Radius` tells the build how to give each photon its kernel radius. There are four policies.

| Policy | Each photon's radius |
|---|---|
| `Radius::knn(np, max_radius)` | The distance to its `np`-th nearest deposit, but at most `max_radius`. |
| `Radius::global(r0, alpha, pass, dims)` | One radius for every photon, `radius::global(r0, alpha, pass, dims)`, which shrinks from pass to pass. |
| `Radius::per_query()` | None of its own. Each lookup brings the radius in `Query::r`. |
| `Radius::deposited()` | The `Deposit::radius` you pushed with it. |

Rules for `knn`:

- `np` must be at least 1 and `max_radius` above 0.
- A deposit with fewer than `np` others within `max_radius` gets `max_radius`.
- The default `max_radius` is no cap, and such a photon then has no finite radius. A lookup
  does not find it unless it clips the radius with `Query::r`.
- `max_radius` also caps the search that sets the time width of a timed deposit.
- A GPU device finds at most 64 neighbours.

Rules for `global`:

- `pass` counts from 0. `alpha` is usually 2/3.
- `r0` must be finite and above 0, and `alpha` above 0 and at most 1.
- `dims` is 2 for photons on surfaces and for volume photons gathered along rays. It is 3 for
  volume photons gathered at points. `Radius::global` takes no other value. A `dims` of 1 exists
  only in the free function `radius::global`, for beams.

A build refuses a radius that breaks these rules with `CSK_ERROR_INVALID_ARGUMENT` and leaves
the store as it was.

Rules for `per_query`:

- Every `gather` and `pick` must set `Query::r` to a finite radius above 0. A lookup with any
  other `r` returns at once and finds nothing. In the same way, a `gather_ray` needs a finite
  `RayQuery::r0`, and `r0` or `dr` above 0.

Rules for `deposited`:

- A radius of 0 is never found. A NaN or a negative radius fails the build.
- An infinite radius is found by every lookup that has a finite `Query::r` above 0.

`desc` is the C descriptor that the factories fill. Its fields are `policy`, `knn`,
`max_radius`, `r0`, `alpha`, `pass` and `dims`.

### `run_passes`

```cpp
template <class R, class T, class U>
bool run_passes(PhotonDeposits<R> const& store, uint64_t count, Radius const& radius,
                T&& trace, U&& use);
```

`run_passes` renders the photons numbered 0 to `count − 1` in as many builds as the store's
capacity and the memory allow. It splits them into consecutive ranges. For each range it empties
the map and the store, calls `trace(first, last)`, builds the map, and calls `use(first, last)`.

| Callback | Signature | What it must do |
|---|---|---|
| `trace` | `void(uint64_t first, uint64_t last)` | Trace photons `first` to `last − 1` and push their deposits into `store`. |
| `use` | `void(uint64_t first, uint64_t last)` | Read the map that holds those photons, for example by rendering camera paths. |

Rules:

- Both callbacks run on the calling thread and must not throw. They may start parallel work
  inside.
- When a build runs out of room, the library retries the first half of the range and keeps the
  smaller size for later runs. It then calls `trace` again for photons it has already asked
  for. `trace` must give the same photons for the same indices and must have no other effect,
  such as a count of emitted photons.
- Each retry sends a warning to `DeviceDesc::error`. It does not set the device's error.
- With `Radius::knn`, the whole count is one build, because each radius depends on all the
  photons. A count that does not fit fails the call with `CSK_ERROR_CAPACITY` or
  `CSK_ERROR_OUT_OF_MEMORY`, and `use` is not called.
- The ranges together are one pass. The number of photons in each photon's flux is therefore
  `count`, not the size of a range.

### `clear`, `size` and `generation`

| Member | What it does |
|---|---|
| `void clear()` | Empties the map and frees its memory. |
| `uint32_t size() const` | The number of photons in the map. |
| `uint32_t generation() const` | A number that identifies the map's contents. It is 0 at first. Each build or clear of a CPU map takes a value that no other map or guide has had. A copy of a map on another device carries the generation of its source. |

### `view` and `PhotonMapView`

```cpp
template <class R> PhotonMapView<R> view() const;        // PhotonMap

template <class R> struct PhotonMapView {
    PhotonBall const* balls = nullptr;
    R const* records = nullptr;
    PhotonTime const* times = nullptr;
    uint16_t const* bits = nullptr;
    PhotonNode const* nodes = nullptr;
    PhotonBox root;
    uint32_t n = 0;
    bool per_query = false;

    R const& operator[](uint32_t i) const;               // the record of photon i
    uint16_t host_bits(uint32_t i) const;                // its Deposit::host_bits
};

struct alignas(16) PhotonBall {
    Vec3f pos;
    float radius = 0.0f;                                 // its kernel radius
};
```

`map.view<R>()` returns the view that the lookups take. It is a small struct that you may copy
freely.

Rules:

- `R` must be the record type of the store the map was built from. If its size differs, the
  view is empty.
- A view is valid until the map's next build or clear, or until the map is destroyed. An
  upload, a copy or a download into the map ends it too.
- A lookup's index `i` is the photon's place in the map, which is not the order you pushed in.

| Field | Meaning |
|---|---|
| `balls` | The photons in the map's order, 16 bytes each. `balls[i].pos` is the position of photon `i` and `balls[i].radius` its kernel radius. The radius is infinity in a `Radius::per_query()` map, whose lookups bring their own. |
| `records` | Your records, in the same order. |
| `times` | One `PhotonTime` for each photon of a timed map. Null otherwise. |
| `bits` | The photons' `host_bits`. |
| `nodes`, `root` | The search tree, for the lookups. |
| `n` | The number of photons. |
| `per_query` | Whether the map was built with `Radius::per_query()`. |

### `records`

```cpp
template <class R> Records<R> records() const;           // PhotonMap
```

`records<R>()` gives each photon's record and `host_bits` by index, whatever the map's layout
in memory. `Records<R>` has `operator[](i)` and `host_bits(i)`, like the view. A GPU map with
an acceleration structure has no `view`, and `records` is how you read its photons
([GPU reference](gpu.md)).

## Lookups

Declared in `photon.h` and `klist.h`. Taught in the [tutorial](../tutorials/path-tracer.md),
[Choosing a radius](../guides/radius.md) and [Volumes](../guides/volumes.md). The exact meaning
of every weight is in [Conventions](conventions.md#radii-kernels-and-weights).

Lookups are function templates. They compile into your code and call a function of yours for
each photon they find. They only read the map, so any number of threads may run them at once.

### `Query`

```cpp
struct Query {
    Vec3f x;
    float u = 0.0f;
    float r = 0.0f;
    float time = -1.0f;
};
```

| Field | Meaning |
|---|---|
| `x` | The point to look up. |
| `u` | A uniform random number in [0, 1). Only `pick` uses it. |
| `r` | If above 0, no photon's radius exceeds `r` in this lookup. Use the pixel's footprint at `x`. A per-query map requires it. |
| `time` | The camera path's time as a fraction of the shutter. A negative value means the lookup has no time. |

### `Kernel`

```cpp
enum class Kernel : uint8_t { Cone, Uniform, Biweight };

float kernel(Kernel k, float w, float d2, float r);
float kernel_radius(float own, float r);
```

The kernel is the shape of the weight that a photon receives across its disc. Every kernel
integrates to 1 over the disc of radius r, so the weight already contains the division by the
disc's area. In the table, d is the distance from the photon to the lookup point.

| Value | Weight | Source |
|---|---|---|
| `Kernel::Cone` | 3 (1 − d / r) / (π r²) | The cone filter of Jensen, Christensen and Suykens (2001) with k = 1 [Jen01c §2.3.2] |
| `Kernel::Uniform` | 1 / (π r²) | Hachisuka and Jensen (2009) [HJ09] |
| `Kernel::Biweight` | 3 (1 − d² / r²)² / (π r²) | Silverman's biweight in two dimensions, as the beam radiance estimate of Jarosz, Zwicker and Jensen (2008) uses it [Jar08 eq. 22] |

`kernel(k, w, d2, r)` returns `w` times the kernel at squared distance `d2`. `kernel_radius(own,
r)` is the radius a lookup uses for a photon. It is the photon's own radius, or `r` where `r` is
above 0 and smaller. The lookups call both for you.

### `gather`

```cpp
template <class R, class V, class A = AcceptAll>
void gather(PhotonMapView<R> const& m, Query const& q, Kernel k, V&& visit, A&& accept = {});
```

`gather` calls `visit(uint32_t i, float w)` for every photon whose radius reaches `q.x`. `i` is
the photon's index in the view. `w` is the kernel's weight times the photon's time kernel, which
is 1 unless the map is timed ([Motion blur](#motion-blur)). The estimate of radiance is the sum
of BSDF × flux × `w` over the visits.

Rules:

- Use the BSDF without the cosine ([Conventions](conventions.md#the-bsdf-takes-no-cosine)), and
  divide by nothing more.
- A photon counts when d² < r², strictly. A photon at exactly its radius is not found.
- `gather` skips a photon whose weight is 0 or not finite.
- Over a map built with `Radius::deposited()`, a lookup with `q.r == 0` finds every deposit
  whose own ball holds `q.x`. This is the lookup of the visible points style of SPPM
  ([guide](../guides/sppm.md)).
- The order of the visits is fixed for one version of the library, not across versions
  ([Determinism](determinism.md)).

### `pick`

```cpp
struct Picked {
    uint32_t index = kNone;
    float scale = 0.0f;
    explicit operator bool() const;              // false if no photon was picked
};

template <class R, class W, class A = AcceptAll, class S = SeeNone>
Picked pick(PhotonMapView<R> const& m, Query const& q, Kernel k, W&& weight, A&& accept = {},
            S&& seen = {});
```

`pick` chooses one of the photons that `gather` would visit. It chooses photon i with a
probability in proportion to kernel weight × `weight(i)` × time kernel. `scale` is the sum of
those products divided by `weight(index)`. BSDF × flux × `scale` is then a one-sample estimate
whose mean is the gather's sum. This is the pick of Conty Estevez and Kulla (2020) [CK20 §6.1].

```cpp
csk::Query q{x};
q.u = rng.uniform();
q.r = footprint;
csk::Picked const k = csk::pick(view, q, csk::Kernel::Uniform,
                                csk::FluxLuminance<csk::RgbPhoton>{view, luminance});
if (k)
    L = L + beta * bsdf(view[k.index].dir) * view[k.index].flux * k.scale;
```

| Argument | Signature | Meaning |
|---|---|---|
| `weight` | `float(uint32_t i)` | How much photon `i` matters, for example the luminance of its flux. |
| `accept` | `bool(uint32_t i)` | Optional. See [Candidate tests](#candidate-tests). |
| `seen` | `void(uint32_t i, float w)` | Optional. See below. |

Rules:

- `weight(i)` must be positive for every photon whose flux is not zero. A photon with weight 0
  is never picked, so its light would be lost.
- Set `q.u` to a new uniform random number for each lookup.
- Test the result before you use it. `pick` returns no photon when it finds none, or when the
  scale would not be finite.
- Prefer `Kernel::Uniform`, which is more efficient for picks.

**`seen`.** A guide learns from every photon that a lookup could see, not only from the one
picked. If you pass `seen`, the walk reaches each photon's own radius, without the clip of
`q.r`. It calls `seen(i, w)` for each accepted photon within that radius, where `w` is kernel
weight × `weight(i)` × time kernel at the photon's own radius. Pass that `w` to `guide::credit`.
A per-query map's photons have no radius of their own, so `seen` is never called there.

### `gather_knn`

```cpp
struct HeapEntry {
    float d2;
    uint32_t i;
};

template <class R, class V, class A = AcceptAll>
float gather_knn(PhotonMapView<R> const& m, Query const& q, uint32_t k, float r_max,
                 HeapEntry* heap, V&& visit, A&& accept = {});
```

`gather_knn` finds the `k` accepted photons nearest to `q.x` within the distance `r_max`. It
calls `visit(uint32_t i, float d2)` once for each, with the squared distance. It returns the
squared radius r² of the ball that holds them, or `r_max²` if it found fewer than `k`. This is
the original estimate of the Jensen course notes [Jen01c §2.3.1], which divides the summed flux
by the area π r².

```cpp
csk::HeapEntry heap[50];
csk::Vec3f sum{};
float const r2 = csk::gather_knn(view, csk::Query{x}, 50, r_max, heap, [&](uint32_t i, float) {
    sum = sum + bsdf(view[i].dir) * view[i].flux;
});
csk::Vec3f const L = sum / (csk::pi<float> * r2);
```

Rules:

- `heap` must point to storage for `k` entries. The function uses it as scratch space.
- The function ignores the photons' own radii, `q.r` and `q.time`. It reads only `q.x`.
- It passes no weight. Divide by the area yourself, as above.
- It runs on the CPU only.

### `RayQuery`

```cpp
struct RayQuery {
    Vec3f o, d;
    float t0 = 0.0f, t1 = infinity;              // infinity: the float +inf
    float r0 = 0.0f, dr = 0.0f;
    float time = -1.0f;

    float r(float t) const;                      // the clip at t
};
```

A `RayQuery` is the part of a camera ray from `o + t0 * d` to `o + t1 * d`.

| Field | Meaning |
|---|---|
| `o`, `d` | The ray's origin and direction. `d` must have unit length. |
| `t0`, `t1` | The segment's ends, with `t0` at least 0. The default `t1` is infinite. |
| `r0`, `dr` | A clip on each photon's radius. With `dr` above 0 the clip is a cone, `r0 + dr * t` at distance t along the ray, and the ray finds nothing where the cone's radius is 0. The cone of a pinhole camera's ray starts at `r0 = 0`. With `dr = 0` the clip is `r0`, as `Query::r`. With `r0 = dr = 0`, or with an infinite `r0`, the photons keep their own radii. `r0` and `dr` must not be negative. |
| `time` | As `Query::time`. |

### `gather_ray`

```cpp
template <class R, class V, class A = AcceptAll>
void gather_ray(PhotonMapView<R> const& m, RayQuery q, Kernel k, V&& visit, A&& accept = {});
```

`gather_ray` finds the volume photons near a segment of a camera ray. It is the beam radiance
estimate [Jar08 eq. 21]. It calls `visit(uint32_t i, float t, float w)` for each photon found.
`t` is the photon's position projected onto the ray, and `w` is the two-dimensional kernel at
the photon's distance from the ray, times the time kernel. The estimate is the sum of `w` times
what the medium contributes, for which `HgMedium` is the ready-made functor. This is the lookup
of `examples/fog.cpp`.

```cpp
csk::RayQuery const q{
    s.pixel(i) + csk::Vec3f{0.0f, 0.0f, top}, {0.0f, 0.0f, -1.0f}, 0.0f, top};
csk::gather_ray(view, q, csk::Kernel::Biweight, [&](uint32_t j, float t, float w) {
    img[i] = img[i] + fog(view[j], t, q) * w;
});
```

Rules:

- A photon counts when its projection `t` lies in [`t0`, `t1`), so consecutive segments of one
  ray count each photon once.
- A photon also needs its distance from the ray to be below its radius, clipped by `q.r(t)`.
- Over a per-query map, `r0` must be finite, and `r0` or `dr` above 0.
- Compile the calling code with standard floating-point rules. Options such as `-ffast-math`
  can make the search miss photons ([Determinism](determinism.md)).
- Take the view from `PhotonMap::view`. Its box, `root`, lets a ray with an infinite `t1` skip
  most of the map.

### `ray_visit`

```cpp
struct RayVisit {
    float t = 0.0f, r = 0.0f, w = 0.0f;
};

template <class R, class A = AcceptAll>
RayVisit ray_visit(PhotonMapView<R> const& m, uint32_t i, RayQuery const& q, Kernel k,
                   A&& accept = {});
```

`ray_visit` tests one photon `i` against a segment exactly as `gather_ray` does. `t` is the
photon's projection, `r` is its radius there, and `w` is the weight that `gather_ray` would
pass, or 0 if `gather_ray` would not visit it. You need it on a GPU, to weigh the pairs that a
batch lookup along rays returns. `gpu.h` adds an overload for `optix::Photons<R>`.

### Candidate tests

```cpp
struct AcceptAll;      // accepts every photon
struct SeeNone;        // the default `seen` of pick, which does nothing
```

Every lookup takes an optional `accept(uint32_t i)` that returns `bool`. The lookup calls it for
each photon within reach, before the photon enters any sum, pick or count. Return `false` to
leave the photon out. Because the test runs first, a rejection never biases the result.
`AcceptAll` is the default.

A lookup searches a sphere around `x`, so it can find photons on the other side of a thin wall
or around a corner. A typical test therefore compares a normal in the photon's record with the
surface at the lookup point, as Kern, Brüll and Grosch do [Kern23 §3.6]. Another test compares
the photon's `host_bits`, which [Conventions](conventions.md#path-length) uses to limit path
length.

### `KList`

```cpp
template <uint32_t K> struct KList {
    uint32_t seed = 0;
    uint32_t n = 0;
    uint32_t index[K] = {};
    float weight[K] = {};

    void operator()(uint32_t i, float w);                // a visit function for gather
    template <class V> void replay(V&& visit) const;     // visit(i, w * n / min(n, K))
};
```

A `KList` is a `visit` function that keeps at most `K` of the photons a gather visits, chosen
uniformly at random [Kern23 §3.8]. `replay` then calls your function for each kept photon with
its weight scaled up, so the replayed sum has the gather's sum as its mean. When the gather
visits `K` photons or fewer, the two sums are equal. A `KList` works with `csk::gather` and with
the GPU's `csk::optix::gather`, and it limits what one lookup must keep to `K` photons.

```cpp
csk::KList<8> list{seed};
csk::gather(view, q, csk::Kernel::Uniform, list);
list.replay([&](uint32_t i, float w) { L = L + beta * bsdf(view[i].dir) * view[i].flux * w; });
```

Rules:

- `K` must be above 0.
- Give each lookup a different `seed`, for example from its pixel and pass.
- After the gather, `n` is the number of photons visited.

## Radius helpers

Declared in `radius.h`. Taught in [Choosing a radius](../guides/radius.md) and
[Stochastic progressive photon mapping](../guides/sppm.md).

### `radius::global`

```cpp
float radius::global(float r0, float alpha, uint32_t pass, int dims = 2);
```

`radius::global` returns the radius of pass number `pass` in the shrinking schedule of Knaus
and Zwicker (2011) [KZ11 eq. 15]. Pass 0 has radius `r0`. Each further pass multiplies the
radius, raised to the power `dims`, by (i + `alpha`) / (i + 1). Here i is the number of passes so
far. `Radius::global` uses this function. Call it yourself for a radius that the library does
not set, such as a photon beam's width.

| `dims` | Use it for |
|---|---|
| 2 | Photons on surfaces, and volume photons gathered along rays with `gather_ray`. |
| 3 | Volume photons gathered at points. |
| 1 | The width of a photon beam, after Jarosz, Nowrouzezahrai, Thomas, Sloan and Zwicker (2011) [PPB11 eqs. 16-17]. |

Rules:

- `alpha` sets how fast the radius shrinks. 1 keeps `r0` forever. A smaller value shrinks the
  radius faster, which gives less blur and more noise. 2/3 is the usual value.
- The function loops over the passes, so its cost grows with `pass`.

### `radius::PixelState` and `radius::sppm_update`

```cpp
template <class S, class F = float> struct radius::PixelState {
    F r = 0;
    F n = 0;
    S tau{};
};

template <class S, class F>
void radius::sppm_update(F& r, F& n, S& tau, uint32_t m, S const& phi, F alpha);
template <class S, class F>
void radius::sppm_update(PixelState<S, F>& p, uint32_t m, S const& phi, F alpha);
```

These implement the per-pixel statistics of stochastic progressive photon mapping [HJ09], in
the form that pbrt uses. `PixelState` holds a pixel's radius `r`, its photon count `n` and its
accumulated flux `tau`. `S` is your colour type and `F` your floating-point type.

Call `sppm_update` after each pass for each pixel. `m` is the number of photons the pixel's
lookup found in the pass, and `phi` is the sum of their contributions, path throughput × BSDF ×
flux. The update takes three steps.

1. The new count is `n` + `alpha` × `m`.
2. The new radius is `r` × √(new count / (`n` + `m`)).
3. The new `tau` is (`tau` + `phi`) × (new radius)² / `r`².

Rules:

- With `m == 0` the function changes nothing.
- `S` must support `S + S`, `S * F` and `S / F`.
- If you keep your own pixel struct, pass its fields to the first form.
- `alpha` takes the type `F` from the other arguments, so `2.0 / 3.0` compiles when `F` is
  `float`.

## Photon walk helpers

Declared in `walk.h`. Explained in [Conventions](conventions.md#tracing-photons).

A photon carries flux, and flux scatters slightly differently from the radiance of a camera
path. Veach (1997) describes the difference [Vea97 §3.7.6]. These three functions are the parts
that renderers most often get wrong.

```cpp
float roulette_survival(float before, float after);
float adjoint_shading_factor(Vec3f wo, Vec3f wi, Vec3f ng, Vec3f ns);
float adjoint_refraction_scale(float eta);
```

| Function | Returns | How to use it |
|---|---|---|
| `roulette_survival` | min(1, `after` / `before`) | The probability that a photon survives Russian roulette at a scatter [Jen01c §2.1.2]. `before` and `after` are one scalar of the photon's throughput before and after the scatter, such as its largest channel or its luminance. Divide a survivor's throughput by the probability. |
| `adjoint_shading_factor` | \|`wo`·`ns`\| \|`wi`·`ng`\| / (\|`wo`·`ng`\| \|`wi`·`ns`\|), or 0 where that is undefined | Multiply the photon's throughput by it wherever the shading normal `ns` differs from the geometric normal `ng` [Vea97 §5.3]. `wo` points back along the photon's incoming ray and `wi` along its scattered ray. |
| `adjoint_refraction_scale` | `eta`² | Multiply by it at a refraction if your BSDF divides refracted radiance by `eta`² [Vea97 §5.2]. `eta` is the relative index of refraction along the scattered direction. |

## MIS weights

Declared in `mis.h`. Taught in [Glossy caustics with MIS](../guides/mis.md).

A glossy caster makes caustics that both photons and path tracing can render. These weights
share that light between the two, so that the two parts add up to the whole. They are the
approximate multiple importance sampling of [CK20 §7.1].

```cpp
float mis::light_weight(float pb, float pl, int np = 16);
float mis::photon_weight(float pb, float pl, int np = 16);
float mis::pl(float light_pdf, float bsdf_pdf, bool bsdf_delta);
```

| Function | Returns | Multiply it into |
|---|---|---|
| `mis::photon_weight(pb, pl, np)` | 1 / (1 + `pb` / (`np` × `pl`)) | A photon's contribution at a lookup. |
| `mis::light_weight(pb, pl, np)` | 1 / (1 + `np` × `pl` / `pb`) | The light that a camera path reaches through casters. |
| `mis::pl(light_pdf, bsdf_pdf, bsdf_delta)` | `light_pdf` if `bsdf_delta` is true or `light_pdf` is the smaller, else `bsdf_pdf` | Nothing. It computes the `pl` argument. |

| Argument | Meaning |
|---|---|
| `pb` | The pdf with which the receiver's BSDF samples the direction toward the caster. |
| `pl` | The result of `mis::pl`. That is the light's pdf at the last vertex of the path before the light, or the BSDF pdf of the last ray where that is smaller. Store it in the photon's record as `light_pdf`. |
| `np` | The number of photons that one lookup stands for. Use the same value on both sides. |

The two weights sum to 1 when both sides use the same `pb`, `pl` and `np`.

```cpp
struct mis::Chain {
    float pb = 0.0f;
    int32_t length = -1;
    uint8_t caster = 0;
};

mis::Chain mis::receiver(float pdf, bool has_nondelta, bool is_delta);
mis::Chain mis::through(mis::Chain c);
mis::Chain mis::scatter(float pb);
bool mis::lit(mis::Chain const& c, int32_t max_bounces);
```

A `Chain` tracks, along a camera path, whether the light it may reach is light that the photons
also hold. Keep one in your path state.

| Field | Meaning |
|---|---|
| `pb` | The sampling pdf at the receiver that started the chain. |
| `length` | The number of casters the path has crossed since that receiver. −1 means no chain. |
| `caster` | 1 if the path's latest vertex is a caster. |

| Function | Call it | Result |
|---|---|---|
| `mis::receiver(pdf, has_nondelta, is_delta)` | At a surface that is not a caster, after you sample its BSDF. `pdf` is the pdf of the sample. | A new chain of length 0 if the surface has a non-delta lobe and the sample did not come from a delta lobe. Otherwise no chain. |
| `mis::through(c)` | At each caster. | The chain one caster longer. A path with no chain stays without one. |
| `mis::scatter(pb)` | At a scatter in a medium whose light you take from photon beams. `pb` is the pdf of the phase function's sample. | A new chain of length 0. |
| `mis::lit(c, max_bounces)` | When the path reaches a light. | True if the chain's latest vertex is a caster and `1 <= length < max_bounces`. Then multiply the light by `mis::light_weight(c.pb, pl)`. |

`max_bounces` is the bounce limit of your photon walk, so that the path tracer hands over only
the paths that the photons can hold.

## Guiding

Declared in `causticskit.hpp` (`Guide`, `GuideDesc`), `causticskit.h` (`CSKEmitter`,
`CSKCaster`, the descriptor's fields) and `guide.h` (namespace `csk::guide`). Taught in
[Guided emission](../guides/guiding.md).

A guide decides which light each photon leaves and in which direction. It then learns, from the
credits your lookups give it, which directions reach the image. The method is the photon
guiding of [CK20 §4-5].

```cpp
class Guide {
  public:
    static constexpr uint32_t kBothChannels;     // the default of a GPU guide's collect

    Guide();                                     // an empty handle
    explicit Guide(Device const& device);

    bool build(GuideDesc const& desc);
    bool update(uint32_t k);
    bool reset();

    guide::GuideView view() const;
    guide::FeedbackView feedback() const;
    uint32_t generation() const;
};
```

| Member | What it does | Rules |
|---|---|---|
| `build(desc)` | Makes the guide from a descriptor. | Every build first empties the guide, so a failed build leaves it empty. A guide of pairs whose cells do not fit the memory budget is refused. Fall back to `GuideDesc::power`. |
| `update(k)` | Folds every credit so far into the guide [CK20 eqs. 6-7]. | Call it before photon pass `k`, for `k` of 1 or more, between passes. A power guide learns nothing, and `update` leaves it unchanged. |
| `reset()` | Forgets what the guide has learned. | Between passes. |
| `view()` | The view that `guide::sample` and `guide::aim` read. | Valid until the next `build`, `update` or `reset`. Take it again after each. |
| `feedback()` | The view that `guide::credit` writes. | The same. |
| `generation()` | A number that identifies the guide's contents, as a map's. | 0 for a new guide. It changes whenever `build`, `update` or `reset` changes the guide. |

[`examples/guided.cpp`](../../examples/guided.cpp) shows the whole cycle, and
[Guided emission](../guides/guiding.md) explains it step by step.

### `GuideDesc`

```cpp
struct GuideDesc : CSKGuideDesc {
    GuideDesc();
    static GuideDesc pairs(CSKEmitter const* emitters, uint32_t n_emitters,
                           CSKCaster const* casters, uint32_t n_casters, float const* priors,
                           uint32_t tile_res = 16);
    static GuideDesc caster_free(float const* light_weights, uint32_t n_lights,
                                 uint32_t tile_res = 16);
    static GuideDesc power(CSKEmitter const* emitters, uint32_t n_emitters, float const* powers);
};
```

| Factory | The guide it describes |
|---|---|
| `GuideDesc::pairs` | One table of cells for each pair of a light and a caster [CK20 §4.1-4.3]. Photons leave toward the casters, and the guide learns which cells reach the image. `priors[e * n_casters + c]` is the starting weight of emitter `e` and caster `c`. |
| `GuideDesc::caster_free` | The same learning with no casters. Each light has one table over its own emission, after Kern, Brüll, Kastning and Grosch (2026) [FG+ §4.1]. `light_weights[e]` is the starting weight of light `e`, for example its power. The lights are numbered 0 to `n_lights − 1`. |
| `GuideDesc::power` | No learning. Each light is chosen in proportion to its power, as in Jensen (1996) [Jen96]. |

After `pairs` or `caster_free`, also set `n_photons` on the result to the number of photons you
emit in a pass.

| Field | Meaning |
|---|---|
| `kind` | `CSK_GUIDE_POWER` or `CSK_GUIDE_PAIRS`. The factories set it. |
| `emitters`, `n_emitters` | The lights. With `emitters` null, emitter `e` is light `e` and is not infinite. |
| `casters`, `n_casters` | The casters of a pairs guide. |
| `weights` | For pairs, one starting weight for each pair of an emitter and a caster, grouped by emitter. `guide::ck20_prior` computes a good one. For power, one power for each emitter. Every weight must be finite and not negative, and at least one must be above 0. |
| `tile_res` | For pairs. Each table has `tile_res`² cells. 0 means 16. If you give `n_photons`, the library uses fewer cells where photons are few, so that the cells together number about a quarter of the photons [CK20 §4.3]. `0xFFFFFFFF` together with `n_photons` removes the upper limit. |
| `n_photons` | For pairs. The number of photons emitted in a pass. 0 means not given. |

```cpp
typedef struct CSKEmitter {
    uint32_t light;
    uint32_t infinite;
} CSKEmitter;

typedef struct CSKCaster {
    uint32_t id;
    float center[3];
    float radius;
} CSKCaster;
```

| Field | Meaning |
|---|---|
| `CSKEmitter::light` | Your renderer's id for the light. The guide gives it back in `Sample::light`. |
| `CSKEmitter::infinite` | Not zero for an infinite light, such as a sun or an environment. |
| `CSKCaster::id` | Your renderer's id for the caster. The guide gives it back in `Sample::target`. |
| `CSKCaster::center`, `radius` | A sphere that holds the whole caster. The radius is 0 or more. |

Rules:

- The arrays that a descriptor points to are your memory. They must be valid during `build`.
- A caster's sphere must hold all of the caster. A pair never emits toward the part outside.
- A pair whose weight is 0 is left out.

### `guide::sample`

```cpp
struct guide::Sample {
    uint32_t light = kNone;
    uint32_t id = kNone;
    uint32_t target = kNone;
    bool infinite = false;
    Vec2f u_point;
    Vec2f u_dir;
    float density = 0.0f;
    explicit operator bool() const;              // false if there is no photon to emit
};

guide::Sample guide::sample(guide::GuideView const& g, Vec2f u_point, Vec2f u_dir);
```

`sample` chooses the light for one photon, and for a pairs guide also the cell that the photon
leaves through. `u_point` and `u_dir` are two pairs of uniform random numbers.

| Field | Meaning |
|---|---|
| `light` | The id of the chosen light. `kNone` means the guide has no photon to emit. |
| `id` | The guide cell. Store it in the photon's record, so a lookup can credit it. `kNone` for a power guide. |
| `target` | For pairs, the id of the caster that the photon's first hit must be. `kNone` means any surface. |
| `infinite` | Whether the light is infinite. |
| `u_point` | Random numbers for the point on the light, or for the direction of an infinite light. Use these, not the ones you passed in. |
| `u_dir` | For pairs, the point inside the chosen cell. `aim` reads it from the sample. With a caster-free guide, give it to your own emission sampling. For a power guide, your numbers unchanged. |
| `density` | The probability density of the choice. For a power guide it is the probability of the light. |

Rules:

- Skip the photon if the sample converts to `false`.
- With a power guide, divide the photon's flux by `density`, as you would by the probability of
  choosing the light.
- With a pairs guide, drop a photon whose first hit is not the caster `target`. The cones of
  different pairs overlap, and this test keeps each light path with one pair.

### `guide::aim`

```cpp
struct guide::Aim {
    Vec3f origin, dir;
    float power_scale = 0.0f;
    float cone_radius = 0.0f;
    float cone_spread = 0.0f;
};

guide::Aim guide::aim(guide::GuideView const& g, guide::Sample const& s, Vec3f light_point);
guide::Aim guide::aim_infinite(guide::GuideView const& g, guide::Sample const& s, Vec3f dir,
                               Vec3f scene_center, float scene_radius);
```

`aim` turns a pairs sample into a ray. For a local light, pass the point on the light that you
sampled with `Sample::u_point`. The photon leaves it inside the cone toward the caster's sphere.
For an infinite light, call `aim_infinite` with the light's direction of travel `dir` and the
scene's bounding sphere. The photon then starts outside the scene and passes through a disc over
the caster.

| Field | Meaning |
|---|---|
| `origin`, `dir` | The photon's ray. Offset the origin off the emitter yourself. |
| `power_scale` | Multiply by it the intensity toward `dir` for a point light, the emitted radiance × cos θ / pdf of the point for an area light, or the power that an infinite light sends through a unit of area that faces it. Then divide by the number of photons in the pass. The result is the photon's flux. |
| `cone_radius`, `cone_spread` | The photon's footprint if it were the only photon, `cone_radius + cone_spread × d` [CK20 §4.3]. Here d is the total length of its path so far, from the light through every bounce. With n photons in a pass, divide the footprint by √n to get a radius for `Radius::deposited()`. |

Rules:

- `aim` and `aim_infinite` apply to a guide built with `GuideDesc::pairs`.
- With `GuideDesc::caster_free`, do not call them. Sample the light's emission as you do
  without a guide, give `Sample::u_dir` to the input that sets the direction, and divide the
  flux by `Sample::density`.

### Prior weights

```cpp
float guide::sphere_solid_angle(Vec3f eye, Vec3f center, float radius);
float guide::ck20_prior(float omega, float p, float w);
```

`ck20_prior` computes the starting weight of one pair [CK20 eqs. 1-2]. `omega` is the solid
angle of the caster's sphere seen from the camera, which `sphere_solid_angle` returns. From
inside the sphere it returns 2π. `p` is the mean pdf, in solid angle, with which your renderer
samples the light from the caster's centre. `w` is the mean of radiance divided by pdf over the
same samples. The result is `omega` × `w` / (1 + 1 / `p`²).

### `guide::credit`

```cpp
enum class guide::Channel : uint32_t { Surface, Beam };

struct guide::FeedbackView {
    uint64_t* surface = nullptr;
    uint64_t* beam = nullptr;
    uint32_t n = 0;
};

void guide::credit(guide::FeedbackView const& f, guide::Channel c, uint32_t id, float w);
uint64_t guide::quantize(float w);
```

`credit` tells the guide that the photons of cell `id` added `w` to the image. Call it from your
lookup's `visit` function, with the `guide` field of the photon's record as `id` and a scalar
such as the luminance of the photon's contribution as `w`. `examples/guided.cpp` does this.

```cpp
csk::guide::credit(feedback, csk::guide::Channel::Surface, view[j].guide, rec709(c));
```

| Channel | Credit it from |
|---|---|
| `Channel::Surface` | Lookups of photons on surfaces, and lookups of volume photons. |
| `Channel::Beam` | Lookups of photon beams. |

Rules:

- Any thread may credit while you render.
- An `id` that is not a cell, such as `kNone`, is ignored.
- A credit must be above 0 and below 2³². The library ignores a NaN and anything not above 0,
  and limits larger values. It rounds each credit to a multiple of 2⁻³², so a credit of 2⁻³³ or
  less is lost. A cell's sum over a pass stops at 2³².
- If your credits are outside that range, multiply all of them by one constant. The update
  divides any common factor out [CK20 §5].
- The sums are exact integers, so the result does not depend on the order of the credits
  ([Determinism](determinism.md)).

`quantize` returns the integer that `credit` adds for `w`.

### The guide's views

`GuideView` is the data that `sample` and `aim` read. You pass it on and rarely read it.

| Field | Meaning |
|---|---|
| `kind` | `guide::Kind::Power` or `guide::Kind::Pairs`. |
| `pairs`, `n_pairs` | The pairs of a pairs guide, as `guide::Pair`. |
| `cells` | The number of cells in one pair's table. |
| `table` | The pairs' tables as one two-dimensional distribution. |
| `power`, `power_cdf`, `power_int` | A power guide's powers and their cumulative sums. |
| `lights`, `infinite`, `n_lights` | A power guide's light ids and flags. |

```cpp
struct guide::Pair {
    uint32_t light;
    uint32_t target;
    Vec3f center;
    float radius;
    float prior;
    uint32_t infinite;
};
```

A `Pair` is one light and one caster. `light` and `target` are your ids. `center` and `radius`
are the caster's sphere. `prior` is the pair's share of the starting weights, and `infinite` is
not zero for an infinite light. The pair of the cell `id` is `pairs[id / cells]`.

## Photon beams

Declared in `causticskit.hpp` (`BeamDeposits`, `BeamMap`, `BeamMapDesc`), `causticskit.h`
(fields) and `beam.h` (namespace `csk::beam`, `BeamMapView`, `FixedSum`). Taught in
[Volumes](../guides/volumes.md).

A *photon beam* is the straight segment that a photon travels through a medium. Storing the
whole segment, and not only the points where the photon scatters, renders caustics in fog with
far fewer photons. The theory is that of Jarosz, Nowrouzezahrai, Sadeghi and Jensen (2011)
[Jar11 §6.2, §7.3], with the widths and culling of [CK20 §6.2]. Beams need a build with
`CAUSTICSKIT_ENABLE_BEAMS`. Check `device.supports("beams")`.

```cpp
csk::BeamDeposits<csk::RgbBeam> beams(dev);
{
    auto block = beams.block(0);
    block.push({p0, p1, radius, 0, 0, cone_slope}, {flux_at_p0, sigma_t});
}
csk::BeamMap map(dev);
bool const built = map.build(beams);             // false on failure, as PhotonMap::build

auto const view = map.view<csk::RgbBeam>();
csk::beam::Query const q{o, d, t_near, t_far, u_width, w_pixel};
csk::FixedSum<3> sum;
map.gather(q, [&](uint32_t i, csk::beam::Hit const& h, float time_weight) {
    csk::Vec3f const v = medium(view[i], h, q) * time_weight;
    for (int c = 0; c < 3; ++c)
        sum.add(c, v[c]);
});
```

Here `medium` is a `csk::HgMedium` ([The medium functor](#the-medium-functor)).

### `BeamDeposits` and `beam::Header`

```cpp
template <class R> class BeamDeposits;           // the members of PhotonDeposits<R>

struct beam::Header {
    Vec3f p0, p1;
    float radius = 0.0f;
    uint16_t csk_reserved = 0;
    uint16_t host_bits = 0;
    float cone_slope = 0.0f;
};
```

A beam store works like a photon store, with the same constructor, blocks and members. Its
`Block::push` takes a `beam::Header` in place of a `Deposit`.

```cpp
void push(beam::Header const& beam, R const& record, PhotonTime time = {});
```

| Field | Meaning |
|---|---|
| `p0`, `p1` | The beam's start and end. |
| `radius` | The width of the beam's kernel at `p0`. |
| `csk_reserved` | Reserved. Leave it 0. |
| `host_bits` | 16 bits for your renderer's own use. |
| `cone_slope` | How much the width grows for each unit of length along the beam. |

Rules:

- `radius` and `cone_slope` must not be negative, and the beam must lie within ±1.844e18 on
  every axis. A beam map refuses other beams. The refusal fails the build and empties the
  store.
- A store drops a beam with an end that is not finite. A build from your own arrays refuses
  it.
- A beam's width does not shrink by itself over passes. Set `radius` from
  `radius::global(r0, alpha, pass, 1)`.

### `BeamMap`

```cpp
struct BeamMapDesc : CSKBeamMapDesc {
    BeamMapDesc();
};

class BeamMap {
  public:
    BeamMap();                                                   // an empty handle
    explicit BeamMap(Device const& device, BeamMapDesc const& desc = {});

    template <class R> bool build(BeamDeposits<R> const& store);
    void clear();

    template <class V> bool gather(beam::Query const& q, V&& visit) const;
    template <class V> bool gather(Query const& q, V&& visit) const;

    template <class R> BeamMapView<R> view() const;
    uint32_t size() const;
    uint32_t generation() const;
};
```

| `BeamMapDesc` field | Default | Meaning |
|---|---|---|
| `build_quality` | `CSK_BUILD_QUALITY_HIGH` | The quality of the map's tree, as Embree's build quality. The other values are `CSK_BUILD_QUALITY_MEDIUM` and `CSK_BUILD_QUALITY_LOW`. |
| `pixel_footprint` | none | A `CSKPixelFootprint` with the camera position `eye[3]` and the `angle` that one pixel subtends, or the `width` of an orthographic camera's pixel. No beam is then narrower than `width` plus `angle` times its distance from the eye [CK20 §6.2.1]. 0 for both means no footprint. |
| `rtc_device` | null | For a CPU map. An Embree `RTCDevice` of your own, or null for the library's. Pass your own to limit Embree's threads or to account for its memory. |
| `gpu` | an instance structure | For a GPU map. |

| Member | What it does |
|---|---|
| `build(store)` | Takes the store's beams and builds the map, under the same rules as `PhotonMap::build`. A timed store's times are kept as you gave them. |
| `clear()` | Empties the map. |
| `gather(beam::Query, visit)` | Calls `visit(uint32_t i, beam::Hit const& hit, float time_weight)` for every beam that the query's part of the camera ray meets. |
| `gather(Query, visit)` | Calls `visit(uint32_t i, beam::PointHit const& hit, float time_weight)` for every beam whose kernel holds the point `q.x`. It reads `q.x`, `q.r` and `q.time`. |
| `view<R>()` | The beams' headers and records by index. Empty if `R` has another size than the map's record. Valid until the map's next build or clear, or an upload, a copy or a download into it. |
| `size()`, `generation()` | As for `PhotonMap`. |

Rules for the gathers:

- They run on the CPU, from any thread.
- The order of the visits is not specified. Sum with `FixedSum` if you need the same bits on
  every run.
- `time_weight` is the beam's time kernel at the query's time. A beam for which it is 0 is not
  visited.
- A beam gather has no `accept` argument. Test `view.headers[i].host_bits` in your `visit`
  function.

### `beam::Query` and `beam::Hit`

```cpp
struct beam::Query {
    Vec3f origin, dir;
    float t_near = 0.0f;
    float t_far = infinity;
    float u_width = 0.0f;
    float w_pixel = 0.0f;
    float time = -1.0f;
};

bool beam::valid(beam::Query const& q);
```

| Field | Meaning |
|---|---|
| `origin`, `dir` | The camera ray. `dir` must have unit length. |
| `t_near`, `t_far` | The part of the ray to gather over. Both must be 0 or more. Both ends count. |
| `u_width` | A uniform random number. It draws each beam's width between the pixel's width and the beam's own [CK20 §6.2.1]. 1 keeps every beam's own width. |
| `w_pixel` | The width of the pixel's footprint. With 0 or less, the library takes the map's `pixel_footprint` at the hit, or the beam's own width if the map has none. |
| `time` | As `Query::time`. |

`valid` says whether a query is within the range the map accepts, which is `t_near` and `t_far`
of 0 or more and coordinates within ±1.844e18.

```cpp
struct beam::Hit {
    Vec3f dir;
    float s, tc, d_cam, k, sin_theta;
};
```

| Field | Meaning |
|---|---|
| `dir` | The beam's unit direction. |
| `s` | The distance along the beam from `p0` to the point nearest the camera ray. |
| `tc` | The distance along the camera ray to the point nearest the beam. |
| `d_cam` | `tc − t_near`. |
| `k` | The kernel, 1 / (2 × width). |
| `sin_theta` | The sine of the angle between the beam and the camera ray. |

The estimate for one beam is flux × scattering coefficient × transmittance × phase function ×
`k` / `sin_theta`, times `time_weight`. `HgMedium` computes all but that last factor.

### `beam::PointHit`

```cpp
struct beam::PointHit {
    Vec3f dir;
    float s, d2, r, k;
};
```

| Field | Meaning |
|---|---|
| `dir` | The beam's unit direction. |
| `s` | The distance along the beam from `p0` to the point's projection. |
| `d2` | The squared distance from the point to the beam's axis. |
| `r` | The kernel's radius there. It is the beam's width at `s`, clipped by `Query::r` when that is above 0. |
| `k` | The uniform kernel, 1 / (π `r`²). For another kernel, call for example `kernel(Kernel::Cone, 1.0f, hit.d2, hit.r)`. |

The estimate for one beam at a point is flux × scattering coefficient × transmittance along the
beam to `s` × phase function × `k`, times `time_weight` [Jar11 §6.2].

### Geometry functions

```cpp
struct beam::PixelFootprint {
    Vec3f eye;
    float angle = 0.0f;
    float width = 0.0f;

    float at(Vec3f const& x) const; // width + angle × |x - eye|
};

float beam::width(beam::Header const& b, beam::PixelFootprint const& f, Vec3f const& x, float s);
bool beam::hit(beam::Header const& b, beam::Query const& q, beam::Hit& h,
               beam::PixelFootprint const& f = {}, beam::Piece const* piece = nullptr);
bool beam::hit(beam::Header const& b, Query const& q, beam::PointHit& h,
               beam::PixelFootprint const& f = {}, beam::Piece const* piece = nullptr);
float beam::cull_distance(float sigma_cull, float u);
```

| Function | What it does |
|---|---|
| `beam::width` | The width of a beam's kernel at the point `x`, at distance `s` along the beam. It is `radius + cone_slope × s`, or the pixel footprint's width at `x` if that is larger. |
| `beam::hit` | The test that the map's gathers run for one beam. It returns whether the beam meets the query and fills the hit. Use it to test beams you hold yourself. |
| `beam::cull_distance` | A random distance, drawn from an exponential distribution of rate `sigma_cull` with the uniform number `u`. Gather beams only that far along the camera ray by setting `t_far`, and give the same `sigma_cull` to `HgMedium`, which divides out the probability [CK20 §6.2.2]. A `sigma_cull` of 0 gives an infinite distance, which is no culling. |

`beam::bounds(header, footprint)` returns the box that a beam's kernel reaches, as a struct with
`lo` and `hi`. `beam::Piece` and `beam::GpuPiece` describe the pieces into which a map cuts its
beams. Only GPU programs see them ([GPU reference](gpu.md)).

### `BeamMapView`

```cpp
template <class R> struct BeamMapView {
    beam::Header const* headers = nullptr;
    R const* records = nullptr;
    PhotonTime const* times = nullptr;
    uint32_t n = 0;
    beam::GpuPiece const* pieces = nullptr;
    beam::PixelFootprint footprint;
    bool instanced = false;

    R const& operator[](uint32_t i) const;       // the record of beam i
    uint32_t beam(uint32_t p) const;
    bool hit(uint32_t p, beam::Query const& q, beam::Hit& h) const;
    bool hit(uint32_t p, Query const& q, beam::PointHit& h) const;
    float visit(uint32_t b, beam::Query const& q, beam::Hit& h) const;
    float visit(uint32_t b, Query const& q, beam::PointHit& h) const;
};
```

On the CPU you use `operator[]` and `headers`. The other members serve GPU programs. `visit`
tests beam `b` as the map's gather does and returns its `time_weight`, or 0 for a miss.
`beam(p)` and `hit(p, ...)` take the index of a piece of a GPU map's acceleration structure.

### `FixedSum`

```cpp
template <std::size_t N> struct FixedSum {
    uint64_t fx[N] = {};

    void add(int c, float v);
    float value(int c) const;
};
```

A `FixedSum` adds floats as integers, in units of 2⁻³². Integer addition does not depend on the
order of the terms, so a sum of visits is the same whatever order a gather visits in. `N` is the
number of channels. `add(c, v)` adds `v` to channel `c`, and `value(c)` returns the channel's
sum as a float.

Rules:

- Terms must be above 0. `add` ignores a NaN and anything not above 0.
- Each term is rounded to the nearest multiple of 2⁻³². A term of 2⁻³³ or less adds nothing.
- A term of 2³² or more is limited to the largest float below 2³². A channel's sum stops at 2³².
- Scale your terms so that they fit this range.

[Determinism](determinism.md) says when you need it.

## Culling

Declared in `causticskit.hpp` (`CullMask`) and `cull.h` (`CullMaskView`). Taught in
[Stochastic progressive photon mapping](../guides/sppm.md).

A cull mask lets a photon pass store only the photons that some lookup can find. Before the
pass, you mark the places that the pass looks up. During the pass, you ask the mask whether a
photon is near a marked place. The method is the photon culling of [Kern23 §3.7].

```cpp
class CullMask {
  public:
    CullMask();                                  // an empty handle
    CullMask(Device const& device, float radius);

    bool clear();
    CullMaskView view() const;
};

struct CullMaskView {
    uint32_t* bits = nullptr;
    float inv_cell = 0.0f;

    void mark(Vec3f x, float r) const;
    bool keeps(Vec3f x) const;
};
```

| Member | What it does |
|---|---|
| `CullMask(device, radius)` | Makes a mask for lookups of radius up to `radius`, which must be finite and above 0. Nothing is marked. |
| `clear()` | Removes every mark. |
| `view()` | The view that marks and tests. It is valid as long as the mask lives. |
| `mark(x, r)` | Marks the surroundings of a lookup at `x` with radius `r`. Any thread may call it. |
| `keeps(x)` | Returns `false` only if no marked lookup can find a photon at `x`. |

```cpp
csk::CullMask mask(dev, largest_radius);
csk::CullMaskView const cull = mask.view();

mask.clear();                                    // before each pass
cull.mark(visible_point, its_radius);            // for every lookup point of the pass
if (cull.keeps(x))                               // in the photon tracer
    block.push({x}, record);
```

Rules:

- Use a mask only when you know every lookup point before you trace the photons. Stochastic
  progressive photon mapping does, with its visible points. A path tracer that finds its lookup
  points while it traces does not.
- Mark each point with the same position and radius, as floats, that its lookup uses.
- The image is unchanged only if the stored photons do not set the radius. That holds for
  `Radius::per_query()`, `Radius::global` and `Radius::deposited()`. Never cull under
  `Radius::knn`, where a photon's radius grows when its neighbours are removed.
- Clear the mask between passes.
- A mask may keep photons that no lookup finds. It never drops one that a lookup would find.
- A mask counts 512 KiB against the memory budget.
- A default-constructed `CullMaskView` keeps every photon, so code can run with or without a
  mask.

## Motion blur

Declared in `photon.h`. Taught in [Motion blur](../guides/motion-blur.md).

With moving objects, each photon path happens at one moment of the shutter interval. A *timed*
store keeps that moment with each deposit, and a lookup at a camera time weighs each photon by
how close in time it is. The method is the time-dependent photon mapping of Cammarano and Jensen
(2002) [CJ02].

```cpp
struct PhotonTime {
    float t = 0.0f;
    float h = 1.0f;
};

float time_kernel(PhotonTime const* d, float u);
```

| Field | Meaning |
|---|---|
| `t` | The time of the photon's path, as a fraction of the shutter interval from 0 to 1. |
| `h` | Half the width of the photon's kernel in time, in the same units. 1 means the whole shutter. |

[`examples/motion.cpp`](../../examples/motion.cpp) uses all three parts, which are a store
with `DepositsDesc::timed` set, a `PhotonTime` in each push, and a time in each query.

Rules:

- Push `h = 1` for a photon whose path met nothing that moves. The photon then counts at every
  camera time.
- Push `h` below 1, for example 0, for a photon whose path met something that moves. The build
  of a photon map then sets `h` from the photon's neighbours in time [CJ02 §7.1].
- A beam map does not set `h`. It keeps the value you push, and treats a value outside (0, 1)
  as the whole shutter.
- A timed photon store builds with `Radius::knn` only.
- Set `Query::time`, `RayQuery::time` or `beam::Query::time` to the camera path's time. A
  negative time turns the time kernel off for that lookup.

`time_kernel(d, u)` returns the weight of a deposit with time `d` at camera time `u`. It is
a box of half width `h` around `t`, folded back at the two ends of the shutter so that none of
its weight is lost. It returns 1 if `d` is null, if `u` is negative, or if `h` is not between 0
and 1. `gather`, `pick` and `gather_ray` already multiply it in, and the beam gathers pass it
to your visitor as `time_weight`. You call it yourself only with `gather_knn` or in your own
loops, as `time_kernel(view.times + i, u)` for a timed map.

## Math types

Declared in `math.h`.

These are the small types that the signatures above use. You do not have to use them in your
renderer. Convert at the calls.

```cpp
template <typename T> constexpr T pi;            // csk::pi<float>
template <typename T> constexpr T two_pi;

template <typename T> struct Vec2 { T x{}, y{}; };
template <typename T> struct Vec3 { T x{}, y{}, z{}; };
using Vec2f = Vec2<float>;
using Vec3f = Vec3<float>;

template <std::size_t N> struct Spectrum { float v[N] = {}; };

struct Frame {
    Vec3f t, b, n;
    Frame();
    explicit Frame(Vec3f normal);
    Vec3f to_local(Vec3f v) const;
    Vec3f to_world(Vec3f v) const;
};
```

| Type | Constructors | Operations |
|---|---|---|
| `Vec3<T>` | `Vec3()` is zero. `Vec3(s)` sets every component to `s` and is explicit. `Vec3(x, y, z)`. | `[]`, `+`, `-`, `*` by a vector or a scalar, `/` by a scalar, unary `-`, `==`, `!=`, `dot`, `cross`, `length`, `length_squared`, `min`, `max`, `max_component`. |
| `Vec2<T>` | `Vec2()`, `Vec2(s)`, which is explicit, and `Vec2(x, y)`. | `[]`, `*` by a scalar. |
| `Spectrum<N>` | `Spectrum()` is zero. `Spectrum(s)` fills and is explicit. For `N` above 1, a constructor takes `N` values. | `[]`, `+`, `-`, `*` by a spectrum or a float, `/` by a float, unary `-`, `dot`. All work sample by sample. |
| `Frame` | `Frame()` is three zero vectors. `Frame(normal)` builds an orthonormal basis around a unit normal. | `to_local` and `to_world` convert a vector between the basis and world space. |

`Spectrum<N>` holds `N` samples of a spectrum. It is the channel type of the spectral records,
where the RGB records use `Vec3f`.

## GPU entry points

Declared in `causticskit.hpp`, `causticskit.h`, `gpu.h` and `optix_programs.h`. Taught in
[GPU rendering](../guides/gpu.md) and [Several devices](../guides/multi-device.md). The
[GPU reference](gpu.md) gives the fields and rules of every name below, under
[Devices](gpu.md#devices), [Stores](gpu.md#stores-on-a-gpu-device),
[Building](gpu.md#building-on-a-gpu-device), [Copies](gpu.md#copies-between-devices),
[Acceleration structures](gpu.md#acceleration-structures),
[OptiX program bodies](gpu.md#optix-program-bodies) and [Batched calls](gpu.md#batched-calls).
This section only says what exists.

On a GPU device, stores, maps, guides and masks live in device memory, and your CUDA kernels and
OptiX programs read them through views. The classes are the ones above. A call that an object's
device cannot perform fails with `CSK_ERROR_INVALID_OPERATION`.

| Name | Header | What it is |
|---|---|---|
| `GpuDeviceDesc` | `causticskit.hpp` | The descriptor of a GPU device, with the CUDA device, context and stream, an optional OptiX context, a memory budget and optional allocation functions. Its fields are `CSKGpuDeviceDesc`'s. |
| `Device(desc)`, `Device(parent, desc)` | `causticskit.hpp` | A GPU device, alone or with a CPU device as its parent. |
| `DepositsDesc::slots` | `causticskit.hpp` | The size of a GPU store's wave, which is the batch of photons that one launch of your device code traces. |
| `PhotonDeposits::slots()`, `PhotonSlots<R>` | `causticskit.hpp`, `gpu.h` | Where device code stores a wave of photons. `PhotonSlots::store(i, deposit, record, time)` fills slot `i`. |
| `PhotonDeposits::compact(count)` | `causticskit.hpp` | Appends the filled slots of a wave to the store. |
| `BeamDeposits::slots()`, `BeamSlots<R>`, `BeamDeposits::compact()` | `causticskit.hpp`, `gpu.h` | The same for photon beams. `BeamSlots::append(key, header, record, time)` adds a beam, and the key sets the beam's place in the store. |
| `arrays()`, `PhotonArrays<R>`, `BeamArrays<R>`, `records(PhotonArrays<R>)` | `causticskit.hpp` | A GPU store's contents as device arrays, or arrays of your own to build from. |
| `download(into, block)` | `causticskit.hpp` | Moves a GPU store into one block of a CPU store. |
| `PhotonMapDesc::gpu`, `BeamMapDesc::gpu`, `build_quality` | `causticskit.h` | The acceleration structure of a GPU map. `CSKGpuAccelDesc::accel` is `CSK_GPU_ACCEL_NONE` (a photon map's default), `CSK_GPU_ACCEL_IAS` (a beam map's) or `CSK_GPU_ACCEL_GAS`. A map with `CSK_GPU_ACCEL_NONE` needs no OptiX. |
| `PhotonMap::build(PhotonArrays<R>, Radius)`, `BeamMap::build(BeamArrays<R>)` | `causticskit.hpp` | Builds a GPU map from your own device arrays. |
| `upload(cpu_map)`, `download(cpu_map)`, `copy_from(gpu_map)` | `causticskit.hpp` | Copy a photon map or a beam map between a CPU device and GPU devices. |
| `PhotonMap::view<R>()` | `causticskit.hpp` | For a map with `CSK_GPU_ACCEL_NONE`, the same `PhotonMapView` as on the CPU, in device memory. `csk::gather` and `csk::pick` run on it inside your kernels. |
| `PhotonMap::photons<R>()`, `PhotonMap::handle()`, `BeamMap::handle()`, `optix::Photons<R>`, `optix::Photon<R>` | `causticskit.hpp`, `gpu.h` | A map with an acceleration structure, as your OptiX programs read it. `handle()` is the traversable to trace against. |
| `PhotonMap::records<R>()`, `Records<R>` | `causticskit.hpp`, `gpu.h` | Records and `host_bits` by index for any GPU map. |
| `GpuQueries`, `GpuRayQueries`, `GpuBeamQueries` | `causticskit.hpp` | Batches of lookup points, ray segments and beam queries in device memory. |
| `GpuPairs`, `PairsView` | `causticskit.hpp`, `gpu.h` | A device buffer of the pairs that a batch lookup found. Pair `k` is `query(k)` and `deposit(k)`. |
| `PhotonMap::find_pairs`, `BeamMap::find_pairs` | `causticskit.hpp` | Batch lookups. They list every pair of a query and a photon, or a query and a beam, that the matching CPU gather would visit. |
| `PhotonMap::pick(queries, desc, guide)`, `GpuPickDesc` | `causticskit.hpp` | A batch `pick`, which can also credit a guide. |
| `ray_visit(optix::Photons<R>, ...)` | `gpu.h` | `ray_visit` for a map with an acceleration structure. |
| `Guide::upload`, `Guide::collect`, `Guide::discard` | `causticskit.hpp` | Copy a CPU guide to a GPU, bring the GPU's credits back, and drop them. `collect` takes the channels as bits, and its default is `Guide::kBothChannels`. `guide::sample`, `guide::aim` and `guide::credit` run in device code on the GPU guide's views. |
| `CullMask` on a GPU device | `causticskit.hpp` | The same mask in device memory. `mark` and `keeps` run in device code. |
| `optix::Trace`, `optix::pick`, `optix::photon_intersection`, `optix::photon_intersection_seen`, `optix::photon_anyhit` | `optix_programs.h` | The bodies of the OptiX programs for a pick. |
| `optix::gather`, `optix::gather_intersection`, `optix::gather_anyhit` | `optix_programs.h` | The bodies of the OptiX programs for a gather. |
| `optix::beam_primitive`, `optix::fixed_sum_payload`, `optix::set_fixed_sum_payload` | `optix_programs.h` | Helpers for your own beam programs. |

## The C API

Declared in `causticskit.h`. [How CausticsKit fits in your renderer](../concepts/overview.md)
says when to use it.

The C API is the library's binary interface. The C++ classes of `causticskit.hpp` are a thin
header-only layer over it, so everything those classes do is available from C99.

| Object | C handle | C++ class | C functions |
|---|---|---|---|
| Device | `CSKDevice` | `Device` | `cskNewDevice`, `cskNewGpuDevice`, then `cskDevice` + `GetError`, `Supports`, `SetMemoryBudget`, `GetStat` |
| Photon store | `CSKPhotonDeposits` | `PhotonDeposits<R>` | `cskNewPhotonDeposits`, then `cskPhotonDeposits` + `Append`, `Clear`, `GetCount`, `GetCapacity`, `HasFailed`. On a GPU also `GetSlots`, `Compact`, `GetArrays`, `Download` |
| Beam store | `CSKBeamDeposits` | `BeamDeposits<R>` | `cskNewBeamDeposits`, then `cskBeamDeposits` + the same endings |
| Photon map | `CSKPhotonMap` | `PhotonMap` | `cskNewPhotonMap`, then `cskPhotonMap` + `Build`, `RunPasses`, `Clear`, `GetData`. On a GPU also `BuildArrays`, `Upload`, `Download`, `CopyFrom`, `FindPairs`, `FindRayPairs`, `Pick` |
| Beam map | `CSKBeamMap` | `BeamMap` | `cskNewBeamMap`, then `cskBeamMap` + `Build`, `Clear`, `GetData`, `Gather`, `GatherPoint`. On a GPU also `BuildArrays`, `Upload`, `Download`, `CopyFrom`, `FindPairs`, `FindPointPairs` |
| Guide | `CSKGuide` | `Guide` | `cskNewGuide`, then `cskGuide` + `Build`, `Update`, `Reset`, `GetData`. On a GPU also `Upload`, `Collect`, `Discard` |
| Cull mask | `CSKCullMask` | `CullMask` | `cskNewCullMask`, `cskCullMaskClear`, `cskCullMaskGetData` |
| Pairs buffer | `CSKGpuPairs` | `GpuPairs` | `cskNewGpuPairs`, `cskGpuPairsGetData` |

The names follow a few patterns.

- **Lifetime.** Each handle has `cskRetain<Object>` and `cskRelease<Object>`, for example
  `cskRetainPhotonMap`. A `cskNew` function returns a handle with one reference, or null on
  failure. The C++ classes call these for you.
- **Methods.** `object.method(args)` is `csk<Object><Method>(handle, args)`. For example,
  `map.build(store, radius)` is `cskPhotonMapBuild(map, store, &radius.desc)`.
- **Descriptors.** Each C descriptor has an init function that sets `size` and the defaults,
  such as `cskDeviceDescInit`, `cskDepositsDescInit`, `cskRadiusDescInit`,
  `cskPhotonMapDescInit`, `cskBeamMapDescInit` and `cskGuideDescInit`. The GPU structs have
  `cskGpuDeviceDescInit`, `cskGpuQueriesInit`, `cskGpuRayQueriesInit`, `cskGpuBeamQueriesInit`,
  `cskGpuPickDescInit`, `cskGpuPhotonArraysInit` and `cskGpuBeamArraysInit`. Call the init
  function before you set any field. The constructors of the C++ descriptors call it. The
  functions that create stores and maps accept a null descriptor for the defaults.
- **Records.** `CSKDepositsDesc` has one more field than `csk::DepositsDesc`, `record_bytes`,
  which is the size of your record. The C++ class sets it to `sizeof(R)`.
- **Pushing.** `Block::push` becomes `cskPhotonDepositsAppend(deposits, block, headers,
  records, times, n)`. It appends `n` headers and `n` records to a block, and `n` times if the
  store is timed.
- **Views.** `view()`, `records()`, `size()` and `generation()` read one struct that a `GetData`
  function fills, such as `CSKPhotonMapData` from `cskPhotonMapGetData`. The others are
  `CSKBeamMapData`, `CSKGuideData` and `CSKCullMaskData`.
- **Errors.** `cskDeviceGetError(device, &message)` is `Device::error`. With a null device it
  returns the reason the thread's last device creation failed. The message stays valid until
  the thread's next call on the device. A call on a null handle, or with a null output pointer,
  records nothing. It returns false, 0 or null.

Several C structs have the same layout as a core type, and the C++ header checks this when it
compiles. You may cast a pointer to the library's arrays from one to the other. Copy a struct of
your own with `memcpy`, because the core type can need a stricter alignment.

| C struct | Core type |
|---|---|
| `CSKPhotonHeader` | `PhotonHeader` |
| `CSKPhotonBall` | `PhotonBall` |
| `CSKPhotonBox`, `CSKPhotonNode` | `PhotonBox`, `PhotonNode` |
| `CSKBeamHeader` | `beam::Header` |
| `CSKPhotonTime` | `PhotonTime` |
| `CSKRayQuery` | `RayQuery` |
| `CSKBeamQuery`, `CSKBeamHit`, `CSKBeamPointHit` | `beam::Query`, `beam::Hit`, `beam::PointHit` |
| `CSKGuidePair` | `guide::Pair` |

**Lookups from C.** `gather`, `pick`, `gather_knn` and `gather_ray` are C++ templates and have
no C functions. A C renderer wraps the ones it uses in a small C++ file. That file fills a view
by hand from `CSKPhotonMapData`.

```cpp
CSKPhotonMapData d;
cskPhotonMapGetData(map, &d);
csk::PhotonBox root;
std::memcpy(static_cast<void*>(&root), &d.root, sizeof(root));
csk::PhotonMapView<MyRecord> const view{
    reinterpret_cast<csk::PhotonBall const*>(d.balls),
    static_cast<MyRecord const*>(d.records),
    reinterpret_cast<csk::PhotonTime const*>(d.times),
    d.host_bits,
    reinterpret_cast<csk::PhotonNode const*>(d.nodes),
    root,
    d.count,
    d.policy == CSK_RADIUS_PER_QUERY};
```

Copy every field as shown. The beam gathers need no view, because
`cskBeamMapGather` and `cskBeamMapGatherPoint` are C functions that take a callback.

Fill `guide::GuideView` and `guide::FeedbackView` from `CSKGuideData` in the same way, as
`Guide::view` and `Guide::feedback` do in `causticskit.hpp`.

**Types that only the C API has.** The C++ classes hide these names.

| C name | What it is |
|---|---|
| `CSKRangeFunction` | `void(void* user, uint64_t first, uint64_t last)`. The `trace` and `use` of `cskPhotonMapRunPasses`, and the `use` of the GPU finds. |
| `CSKBeamVisitFunction`, `CSKBeamPointVisitFunction` | The visitors of `cskBeamMapGather` and `cskBeamMapGatherPoint`. |
| `CSKPointQuery` | The point of `cskBeamMapGatherPoint`, with the `x`, `time` and `r` of a `csk::Query`. |
| `CSKRadiusPolicy` | `CSK_RADIUS_KNN`, `CSK_RADIUS_GLOBAL`, `CSK_RADIUS_PER_QUERY` or `CSK_RADIUS_DEPOSITED`. It is the `policy` of `CSKRadiusDesc`, which the `Radius` functions fill. |
| `CSKGuideKind` | `CSK_GUIDE_POWER` or `CSK_GUIDE_PAIRS`. It is the `kind` of `CSKGuideDesc`. |
| `CSKChannel` | `CSK_CHANNEL_SURFACE` or `CSK_CHANNEL_BEAM`. `cskGuideCollect` takes a set of bits `1u << CSKChannel`. |

Other points:

- No C function throws, and your callbacks must not throw either.
- `CSKKernel` has only `CSK_KERNEL_CONE` and `CSK_KERNEL_UNIFORM`. The GPU pick uses it.
- `cskRuntimeGetVersion()` returns the `CSK_VERSION` that the library was compiled with.
- A library built with `CAUSTICSKIT_API_NAMESPACE` has C++ linkage, so a C program cannot call
  it.

## Version and namespace macros

Declared in `config.h` (generated at build time from `config.h.in`) and `common.h`.

| Macro | Meaning |
|---|---|
| `CSK_VERSION_MAJOR`, `CSK_VERSION_MINOR`, `CSK_VERSION_PATCH` | The three parts of the version. |
| `CSK_VERSION_STRING` | The version as a string, such as `"0.7.0"`. |
| `CSK_VERSION` | One number, 10000 × major + 100 × minor + patch. |
| `CSK_VERSION_GREATER_EQUAL(maj, min, patch)` | True if the headers are at least that version. Use it in `#if`. |
| `CSK_VERSION_NS` | The name of the inline namespace inside `csk` that holds the core. It changes with each minor version. You never write it. |
| `CSK_ENABLE_BEAMS`, `CSK_ENABLE_GPU`, `CSK_TASKING_TBB` | 1 or 0, as this build has photon beams, the GPU runtime, and oneTBB. `Device::supports` gives the same answers at run time. |
| `CSK_VIEW_VERSION` | The version of the layout of the views. A device checks at creation that your headers and the library agree. |
| `CSK_MEMORY_BUDGET_AUTO` | The automatic memory budget, −1. |
| `CSK_HD` | Expands to `__host__ __device__` under a CUDA compiler and to nothing otherwise. |
| `CSK_API`, `CSK_NOEXCEPT`, `CSK_FORCEINLINE`, `CSK_STATIC_LIB` | Used by the headers. You never write them. |
| `CSK_GPU_GEOMETRY_FLAGS_DEFAULT`, `CSK_GPU_GUIDE_EMISSION`, `CSK_GPU_GUIDE_FEEDBACK`, `CSK_GPU_GUIDE_VISIBILITY` | Values for GPU maps and GPU guides ([GPU reference](gpu.md)). |

**Namespaces.** A library configured with `-DCAUSTICSKIT_API_NAMESPACE=<name>` puts every
exported symbol and the namespace `csk` inside `<name>`. Two builds of the library can then
share one process. `config.h` defines `CAUSTICSKIT_API_NAMESPACE` for you.

| Macro | Meaning |
|---|---|
| `CSK_NAMESPACE_USE` | Expands to `using namespace <name>;`, or to nothing without a namespace. Write it once after the include, and the rest of your code is the same either way. |
| `CSK_NAMESPACE_BEGIN`, `CSK_NAMESPACE_END`, `CSK_API_NAMESPACE_BEGIN`, `CSK_API_NAMESPACE_END` | Used by the headers to open and close the namespaces. |

[Installing](../getting-started/install.md) lists the build options that set these macros.
