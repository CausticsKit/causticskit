# Tier 5: volumes, motion blur and the GPU

Each extra is opted into with data: a second map, a time per deposit, or a copy of the map
on a device. `docs/conventions.md` gives the numbers' meanings; this page gives the calls.

## Volume points

The simple route to volume caustics [Šik25 §4.1-4.2]: photons deposited in a medium go
into a second `PhotonMap`, and a camera segment gathers the ones near it by the beam
radiance estimate [Jar08 eq. 21]. `examples/fog.cpp` is the short host: fog under the
examples' mirror, storing at collisions (c = σ_t). `tests/cskref/fog.cpp` (`cskref fog`) images a medium box this way, by
beams and by path tracing, and gates all three against each other.

```cpp
// the walk, at its first scatter event in the medium (Šik25's recipe), into a second pass, points:
block.push({x}, {-d, flux / sigma_s0, guide_id, 0.0f});            // a record holds Phi / c
csk::PhotonMap volume(dev);
volume.build(points, csk::Radius::knn(32));                          // Jar08 §4's radii
auto const view = volume.view<csk::RgbPhoton>();
// a camera segment [t0, t1) inside the medium, its photons' radii clipped to r0 + dr t:
csk::RayQuery const q{o, d, t0, t1, r0, dr};
csk::gather_ray(view, q, csk::Kernel::Biweight,
                [&](uint32_t i, float t, float w) { L += medium(view[i], t, q) * w; });
L *= camera_transmittance_to_t0;                                     // the host's
```

- **c** is the density per unit length at which the walk deposits: σ_s for a walk that
  stores at scatter events, σ_t for one that stores at every collision. A walk that samples
  distances with channel 0's coefficients takes channel 0's c, and its Φ carries each
  channel's Tr_c / Tr_0. A record of Φ itself is wrong by c.
- `medium` is a `csk::HgMedium{sigma_s, sigma_t, g}`: Φ/c · σ_s · e^(−σ_t (t − t0)) ·
  HG. A heterogeneous medium needs the host's own functor: σ_s at the photon's projection
  o + t d and the camera leg's transmittance from its own lookup [Jar08 eq. 21].
- A progressive radius is `csk::Radius::global(r0, alpha, pass)`: the kernel is 2D
  [PPB11 §4].
- `gather_ray` needs IEEE compares and correctly rounded division to find every photon:
  not `-ffast-math`, nor nvcc's `--use_fast_math`.
- It is core only: a C host includes the C++ headers.

## Beams

Beams are the other route [Jar11 §7.3, CK20 §6.2]. The walk pushes each straight segment
through the medium as a beam, and the lookup gathers the beams a camera segment crosses.

```cpp
csk::BeamDeposits<csk::RgbBeam> beams(dev);
beam_block.push({p0, p1, radius, 0, 0, cone_slope}, {flux_at_p0, sigma_t}); // beams.block(b)
csk::BeamMapDesc desc;
desc.pixel_footprint = {{eye.x, eye.y, eye.z}, pixel_angle};        // optional
csk::BeamMap map(dev, desc);
map.build(beams);
auto const view = map.view<csk::RgbBeam>();
csk::beam::Query const q{o, d, t_near, t_far, u_width, pixel_width};
csk::FixedSum<3> sum;                                                // order-free
map.gather(q, [&](uint32_t i, csk::beam::Hit const& h, float kt) {
    csk::Vec3f const v = medium(view[i], h, q) * kt;
    for (int c = 0; c < 3; ++c) sum.add(c, v[c]);
});
```

- A beam is whole: its width is `radius` at p0, growing by `cone_slope` along it [CK20 eq. 5],
  and never narrower than the pixel's footprint where the camera sees it [CK20 §6.2.1]. The
  map cuts it into pieces for its structure; a hit counts in one of them.
- `u_width` is one uniform number for every beam of the query [CK20 §6.2.1]; 1 keeps each
  beam's own width, unrandomised as Jar11 §8.1's, as does any `u_width` where neither
  `pixel_width` nor the footprint gives a pixel width.
- A beam's progressive radius is the host's: `csk::radius::global(r0, alpha, pass, 1)`
  [PPB11 eqs. 16-17]. So is a timed beam's half width h. With h, the radius and h both
  shrink as `csk::radius::global(x0, alpha, pass, 2)` [Mar19 eq. 18, §5: β_R = β_T = 1/2;
  Mar19's time is light's travel time, its kernel the same]. A host that traces each pass's
  photons and camera rays at one time, as pbrt-v4's SPPM does (`RadicalInverse(2, iter)`,
  src/pbrt/cpu/integrators.cpp, `SPPMIntegrator::Render`), needs no times.
- `FixedSum` rounds each term to the nearest 2⁻³², ties to even, so small terms sum without
  bias; a term of at most 2⁻³³ adds nothing, and a sum saturates at 2³²: scale the terms into
  that range.

## Motion blur

A timed pass keeps a path time and a kernel half width per deposit [CJ02], and a lookup at
camera time u weighs each deposit by its time kernel. `examples/motion.cpp` is the short
host: the examples' light and mirror moving, the camera following. `tests/cskref/motion.cpp`
(`cskref motion`) is C5: C3's light and caster moving under a sensor that tracks them.

```cpp
csk::DepositsDesc desc;
desc.timed = true;
csk::PhotonDeposits<csk::RgbPhoton> pass(dev, desc);
block.push({x}, rec, csk::PhotonTime{u_path, met_motion ? 0.0f : 1.0f});
map.build(pass, csk::Radius::knn());                                 // timed: Knn only
csk::pick(view, {x, u_pick, footprint, u_camera}, csk::Kernel::Uniform, weight);
```

- h = 1 means the path met nothing that moves: its deposit counts at every time. Below 1,
  a photon map's build sets h from the deposit's neighbours in time [CJ02 §7.1]; a beam map
  keeps the host's h (Beams, above).
- A timed pass whose every h is 1 builds and looks up bitwise as an untimed one
  (`cskref motion --static`, `PhotonMap.StaticTimedIsUntimed`, `Beams.StaticTimedIsUntimed`).

## The GPU

The GPU runtime copies a CPU-built map to a device, or builds one there over the deposits
the host's device code stores in a GPU `csk::PhotonDeposits` (`gmap.build(deposits, radius)`)
or the beams it appends to a GPU `csk::BeamDeposits`, each with a key that orders them as the CPU
tracer would (`gbeams.build(beams)`; a wave that outgrows its slots is appended
anew), and builds an OptiX acceleration structure over it; the host's own OptiX programs call
`csk::optix`'s bodies, one line each. `examples/gpu.cu` is tier 1 on the device; the
library's GPU tests in `tests/` show the rest. `docs/conventions.md`'s GPU section gives the
runtime's rules: devices and calls, views, the rays' payload words and hit groups, what the
pipeline needs, and the bits a module's flags give its lookups.

**Host side** (`tests/test_optix.cpp`):

```cpp
#include <optix.h>                                    // first: DeviceDesc takes OptiX's table
#include <causticskit/causticskit.hpp>
csk::GpuDeviceDesc desc;
desc.optix_context = optix_context;                   // the host's, on the same CUDA context
csk::Device gpu(cpu_dev, desc);
csk::PhotonMap gmap(gpu);                             // PhotonMapDesc::gpu: GAS or IAS, SBT offset, mask
// each pass, the deposits device code stored (a GPU PhotonDeposits), built where they are:
gmap.build(deposits, csk::Radius::knn(16, scene_radius));
// or a CPU map's, its Knn radii found on the device (the same map; sooner at the sizes
// measured, 10^5 deposits and more):
csk::PhotonMapDesc md;
md.knn_device = gpu.get();
csk::PhotonMap map(cpu_dev, md);
map.build(pass, csk::Radius::knn(16, scene_radius));
gmap.upload(map);
params.photons = gmap.photons<csk::RgbPhoton>();      // in the launch params
// xpu: after gmap.build(deposits, ...) or gbeams.build(beams) on one GPU, copied to the others and the CPU
other_gmap.copy_from(gmap); other_gbeams.copy_from(gbeams); // another GPU device's maps
gmap.download(map); gbeams.download(beam_map);        // as a CPU build of each
```

**Device side** (`tests/optix_link_raygen.cu`, `optix_link_hit.cu`, `optix_klist.cu`, whose
pick is the cone's, to test its weights):

```cpp
extern "C" __constant__ Params params;
extern "C" __global__ void __raygen__render() {
    ...
    csk::Picked const k = csk::optix::pick(params.photons, q, hero, params.weight, {0, 1, 0, 0xFF});
    Sum visit{};                                     // a named visitor type
    csk::optix::gather(params.photons, q, visit, {1, 1, 0, 0xFF});
}
extern "C" __global__ void __intersection__pick() {
    csk::optix::photon_intersection(params.photons, csk::Kernel::Uniform, params.weight);
}
extern "C" __global__ void __anyhit__pick() { csk::optix::photon_anyhit(); }
extern "C" __global__ void __intersection__gather() {
    csk::optix::gather_intersection(params.photons, csk::Kernel::Cone);
}
extern "C" __global__ void __anyhit__gather() { csk::optix::gather_anyhit<Sum>(); }
```

- A gather's visitor is a named type, since `gather_anyhit<V>` instantiates it in another
  program. It sums in fixed point (`tests/kd_walk.h`'s `LinkVisit`, a `FixedSum<1>`),
  or is `csk::KList<K>`, unbiased in any order (`optix_klist.cu`).
- Beam programs keep their own traversal. A beam map's primitive is a piece: the
  intersection program tests `view.hit(p, q, h)` and only then reads beam `view.beam(p)`'s
  record, a load after the piece's (read first, it cost 3-7 % on an RTX 3090), credits the beam and sums through `csk::optix::fixed_sum_payload` and
  `set_fixed_sum_payload`; the raygen packs the six payload words itself
  (`tests/optix_beam.cu`).
- Without a ray-tracing pipeline, a map uploaded or built with
  `MapDesc::accel = CSK_GPU_ACCEL_NONE` gives a `PhotonMapView` over device memory through
  `view<R>()`, and `csk::pick` and `csk::gather` run in a plain CUDA kernel
  (`tests/kd_walk_kernel.cu`).
- A gather's visitor, in a kernel's walk or in `gather_anyhit`, runs inside the walk, at the
  step where its lane finds a photon, so keep it light: count, append an index, update a small
  reservoir (`csk::KList`). For heavy work a pair (a BSDF, many record reads), find the pairs
  (`find_pairs`, under any accel) and credit them in a flat kernel, a pair a thread, as
  [sppm.md](sppm.md)'s classic style does on a GPU. Pairs carry no weight: that kernel applies
  `csk::kernel` and a timed map's `csk::time_kernel` itself.
