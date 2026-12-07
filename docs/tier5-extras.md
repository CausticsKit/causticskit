# Tier 5: volumes, motion blur and the GPU

Each extra is opted into with data: a second map, a time per deposit, or a copy of the map
on a device. `docs/conventions.md` gives the numbers' meanings; this page gives the calls.

## Volume points

The simple route to volume caustics [Šik25 §4.1-4.2]: photons deposited in a medium go
into a second `PhotonMap`, and a camera segment gathers the ones near it by the beam
radiance estimate [Jar08 eq. 21]. `examples/ocref/fog.cpp` (`ocref fog`) images a medium
box this way, by beams and by path tracing, and gates all three against each other.

```cpp
// the walk, at its first scatter event in the medium (Šik25's recipe), into a second pass, points:
block.push({x}, {-d, flux / sigma_s0, guide_id, 0.0f});            // a record holds Phi / c
oc::PhotonMap volume(dev);
volume.build(points, oc::Radius::knn(32));                          // Jar08 §4's radii
auto const view = volume.view<oc::RgbPhoton>();
// a camera segment [t0, t1) inside the medium, its photons' radii clipped to r0 + dr t:
oc::RayQuery const q{o, d, t0, t1, r0, dr};
oc::gather_ray(view, q, oc::Kernel::Biweight,
               [&](uint32_t i, float t, float w) { L += medium(view[i], t, q) * w; });
L *= camera_transmittance_to_t0;                                    // the host's
```

- **c** is the density per unit length at which the walk deposits: σ_s for a walk that
  stores at scatter events, σ_t for one that stores at every collision. A walk that samples
  distances with channel 0's coefficients takes channel 0's c, and its Φ carries each
  channel's Tr_c / Tr_0. A record of Φ itself is wrong by c.
- `medium` is an `oc::HgMedium{sigma_s, sigma_t, g}`: Φ/c · σ_s · e^(−σ_t (t − t0)) ·
  HG. A heterogeneous medium needs the host's own functor: σ_s at the photon's projection
  o + t d and the camera leg's transmittance from its own lookup [Jar08 eq. 21].
- A progressive radius is `oc::Radius::global(r0, alpha, pass)`: the kernel is 2D
  [PPB11 §4].
- `gather_ray` needs IEEE compares and correctly rounded division to find every photon:
  not `-ffast-math`, nor nvcc's `--use_fast_math`.
- It is core only, CPU in v1 (PLAN.md 3.1): a C host includes the C++ headers.

## Beams

Beams are the other route, mr-sanders' [Jar11 §7.3, CK20 §6.2]. The walk pushes each
straight segment through the medium as a beam, and the lookup gathers the beams a camera
segment crosses.

```cpp
oc::BeamPass<oc::RgbBeam> beams(dev);
beam_block.push({p0, p1, radius}, {flux_at_p0, sigma_t});          // beams.block(b), as photons'
oc::BeamMap map(dev);
map.build(beams, max_radius);
auto const view = map.view<oc::RgbBeam>();
oc::beam::Query const q{o, d, t_near, t_far, u_width, pixel_width};
oc::FixedSum<3> sum;                                                // order-free
map.gather(q, [&](uint32_t i, oc::beam::Hit const& h, float kt) {
    oc::Vec3f const v = medium(view[i], h, q) * kt;
    for (int c = 0; c < 3; ++c) sum.add(c, v[c]);
});
```

- `u_width` is one uniform number for every beam of the query [CK20 §6.2.1]; 1 keeps each
  beam's own radius.
- A beam's progressive radius is the host's: `oc::radius::global(r0, alpha, pass, 1)`
  [PPB11 eqs. 16-17].
- `FixedSum` truncates each term to 2⁻³², about −0.5 in its last place per add. A term
  far below 1 loses relative precision, so `fog.cpp` sums n times each term (n photons)
  and divides the total by n.

## Motion blur

A timed pass keeps a path time and a kernel half width per deposit [CJ02], and a lookup at
camera time u weighs each deposit by its time kernel. `examples/ocref/motion.cpp`
(`ocref motion`) is C5: C3's light and caster moving under a sensor that tracks them.

```cpp
oc::PhotonPass<oc::RgbPhoton> pass(dev, 0, /*timed*/ true);
block.push({x}, rec, oc::PhotonTime{u_path, met_motion ? 0.0f : 1.0f});
map.build(pass, oc::Radius::knn());                                 // timed: Knn only
oc::pick(view, {x, u_pick, footprint, u_camera}, oc::Kernel::Cone, weight);
```

- h = 1 means the path met nothing that moves: its deposit counts at every time. Below 1,
  the build sets h from the deposit's neighbours in time.
- A timed pass whose every h is 1 builds and looks up bitwise as an untimed one
  (`ocref motion --static`, `PhotonMap.StaticTimedIsUntimed`, `Beams.StaticTimedIsUntimed`).

## The GPU

The GPU runtime copies a CPU-built map to a device, or builds one there over the deposits
the host's device code stores in an `oc::gpu::Deposits` (`gmap.build(deposits, radius)`),
and builds an OptiX acceleration structure over it; the host's own OptiX programs call
`oc::optix`'s bodies, one line each. `ocref` is CPU only, so the examples are the library's
GPU tests in `tests/gpu/` (PLAN.md 18). `docs/conventions.md`'s GPU section gives the
runtime's rules: devices and calls, views, the rays' payload words and hit groups, what the
pipeline needs, and the bits a module's flags give its lookups.

**Host side** (`tests/gpu/test_optix.cpp`):

```cpp
#include <optix.h>                                   // first: DeviceDesc takes OptiX's table
#include <opencaustics/opencaustics_gpu.hpp>
oc::gpu::DeviceDesc desc;
desc.optix_context = optix_context;                  // the host's, on the same CUDA context
oc::gpu::Device gpu(cpu_dev, desc);
oc::gpu::PhotonMap gmap(gpu);                        // oc::gpu::MapDesc: GAS or IAS, SBT offset, mask
// after each CPU build:
gmap.upload(map);
params.photons = gmap.photons<oc::RgbPhoton>();      // in the launch params
```

**Device side** (`tests/gpu/link_raygen.cu`, `link_hit.cu`, `klist.cu`):

```cpp
extern "C" __constant__ Params params;
extern "C" __global__ void __raygen__render() {
    ...
    oc::Picked const k = oc::optix::pick(params.photons, q, hero, params.weight, {0, 1, 0, 0xFF});
    Sum visit{};                                     // a named visitor type
    oc::optix::gather(params.photons, q, visit, {1, 1, 0, 0xFF});
}
extern "C" __global__ void __intersection__pick() {
    oc::optix::photon_intersection(params.photons, oc::Kernel::Cone, params.weight);
}
extern "C" __global__ void __anyhit__pick() { oc::optix::photon_anyhit(); }
extern "C" __global__ void __intersection__gather() {
    oc::optix::gather_intersection(params.photons, oc::Kernel::Cone);
}
extern "C" __global__ void __anyhit__gather() { oc::optix::gather_anyhit<Sum>(); }
```

- A gather's visitor is a named type, since `gather_anyhit<V>` instantiates it in another
  program. It sums in fixed point (`tests/gpu/kd_walk.h`'s `LinkVisit`, a `FixedSum<1>`),
  or is `oc::KList<K>`, unbiased in any order (`klist.cu`).
- Beam programs keep their own traversal. The intersection program sums through
  `oc::optix::fixed_sum_payload` and `set_fixed_sum_payload`; the raygen packs the six
  payload words itself (`tests/gpu/beam.cu`).
- Without a ray-tracing pipeline, a map uploaded with `MapDesc::accel = OC_GPU_ACCEL_NONE`
  gives a `PhotonMapView` over device memory through `view<R>()`, and `oc::pick` and
  `oc::gather` run in a plain CUDA kernel (`tests/gpu/kd_walk_kernel.cu`).
