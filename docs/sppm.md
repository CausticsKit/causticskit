# SPPM on the library

Stochastic progressive photon mapping [HJ09] keeps a radius, a photon count and a flux sum
τ per pixel, and shrinks each pixel's radius with α = 2/3 after every iteration (pbrt-v3
§16.2). The library has two styles for it, which find the same (visible point, photon)
pairs (`PhotonMap.StylesFindTheSamePairs`):

- **Photon storing**: the photons are the map, and each
  visible point gathers them at its pixel's radius.
- **Classic**, pbrt's own: the visible points are the map, each at its pixel's radius, and
  each photon credits the points whose balls hold it.

For a path tracer's caustics solver, which deposits photons only after specular events,
store photons: they land on few surfaces.

`tests/cskref/sppm.cpp` runs both styles on S0 (`cskref sppm`). The pbrt-v4 fork's
`SPPMIntegrator` (github.com/CausticsKit/pbrt-v4, `src/pbrt/cpu/integrators.cpp`) runs both
on pbrt's scenes, spectral, beside pbrt's own grid.

## The pixel

```cpp
struct Pixel : csk::radius::PixelState<Rgb> {  // r, n, tau
    Rgb phi{};                                 // this iteration's sum, pbrt's Phi_i
    uint32_t m = 0;                            // and its photon count
};
// after each iteration, for every pixel:
csk::radius::sppm_update(p, p.m, p.phi, 2.0f / 3.0f);
p.phi = {};
p.m = 0;
// the estimate after N iterations: p.tau / (N * pi * p.r * p.r)
```

A host that keeps its own pixel struct passes its fields instead:
`sppm_update(r, n, tau, m, phi, alpha)`. The estimate divides by N, the iterations, because
each photon's flux already carries 1 / (photons an iteration) (`docs/conventions.md`).

## Photon storing

Per iteration, after the camera pass has found the visible points:

```cpp
for (i : pixels) cull.mark(vp[i], px[i].r);   // csk::CullMask mask(dev, r0); cull = mask.view()
csk::PhotonDeposits<csk::RgbPhoton> pass(dev); // capacity from the memory budget
// the photon walk, its blocks on any threads: store only where the mask keeps
    if (cull.keeps(d.pos)) block.push(d, rec);
map.build(pass, csk::Radius::per_query());
mask.clear();
for (i : pixels)                              // any threads
    csk::gather(view, csk::Query{vp[i], 0.0f, px[i].r}, csk::Kernel::Uniform, [&](uint32_t j, float) {
        px[i].phi += vp_beta[i] * bsdf_f(i, view[j].dir) * view[j].flux;
        ++px[i].m;
    });
```

The mask is Kern23 §3.7's: photons no visible point can reach are never stored. Size it
for r0, since radii only shrink.

On a GPU, `csk::CullMask mask(gpu, r0)` holds the same bits on the device, and
`mask.view()` is the same view for the host's device code: the launch that finds the
visible points marks, and the launch that fills the deposit slots stores only where the
mask keeps. `mask.clear()` is queued on the device's stream and does not wait, so it goes
before the iteration's marks there (a host that marks on another stream orders it itself).

**Iterations larger than memory.** `run_passes` replaces the build when one iteration's
photons may not fit. It traces, builds and gathers over consecutive ranges of the
iteration's photons, and a build that runs out of room is retried over half its range. The
pbrt-v4 fork's loop, reduced:

```cpp
auto trace = [&](uint64_t first, uint64_t last) { ParallelFor(first, last, tracePhotons); };
auto gather = [&](uint64_t, uint64_t) { /* the gathers above, into each pixel's phi and m */ };
if (!map.run_passes(pass, photons_per_iteration, csk::Radius::per_query(), trace, gather) ||
    !mask.clear())
    report(dev.error());
```

The sums then span the ranges, and `sppm_update` runs once after the call. Both functions
are called on the calling thread, may run parallel loops inside, and must not throw. A
`Knn` radius depends on the whole set, so a `Knn` run is one build. `cskref` does not need
`run_passes`: S0's iterations are small.

A GPU host runs the same loop on the device: `gmap.run_passes(deposits, n, radius, trace,
gather)` with a GPU `csk::PhotonDeposits`; `trace` launches the range's waves into the store's
slots and compacts each. A store that outgrows its capacity is retried as a build out of room
is; while it may be, `compact(count)` returns false without an error, and `trace` may stop.

On a GPU the visible points find their photons with `gmap.find_pairs(points, pairs, credit)`,
by the kd walk or on the RT cores, and a kernel credits the pairs as in the classic style below,
keeping the BSDF out of the walk ([tier5-extras.md](tier5-extras.md), The GPU). Under an IAS or
GAS a `PerQuery` map holds no structure: the find boxes each batch's visible points at their own
radii and traces the photons. Boxing the photons would take the largest radius of all [Kern23
§3.2], so each point would test every photon within that radius.

## Classic

Per iteration, the visible points are the map:

```cpp
csk::PhotonDeposits<uint32_t> points(dev);     // the record: the pixel's index (pbrt: SPPMPixel*)
{
    auto block = points.block(0);
    for (i : pixels) block.push({vp[i], px[i].r}, i);
}
map.build(points, csk::Radius::deposited());   // each point keeps its pixel's radius
auto const view = map.view<uint32_t>();
// in the photon walk, at each deposit x with flux Phi arriving from wi:
csk::gather(view, csk::Query{x}, csk::Kernel::Uniform, [&](uint32_t j, float) {
    Pixel& p = px[view[j]];                    // atomics when the walk is threaded, as pbrt's
    p.phi += vp_beta[view[j]] * bsdf_f(view[j], wi) * Phi;
    ++p.m;
});
```

A point query (`Query::r` = 0) finds every visible point within its own radius.

On a GPU the photon walk need not gather where it deposits. It can store its deposits in a
GPU `csk::PhotonDeposits` store, as the photon-storing style does, and let the visible points' map
find every (deposit, visible point) pair, by the kd walk or, under an IAS or GAS, on the RT
cores through the library's own OptiX module. The host's kernel then credits the pairs:

```cpp
csk::GpuPairs pairs(gpu);
gmap.find_pairs(csk::GpuQueries(store.arrays()), pairs, [&](uint64_t, uint64_t) {
    credit<<<blocks, threads, 0, stream>>>(pairs.view(), csk::records(store.arrays()),
                                           gmap.records<uint32_t>());
});
// credit, pair k: the deposit deposits[view.query(k)] with host_bits(view.query(k)), the
// pixel pixels[view.deposit(k)]
```

The photons are stored at radius 0 (`{x, 0, bits}`), so each is a point query.

The pairs are the visits `csk::gather` makes, so the credit is the walk's visit, moved into a
kernel of its own. With pbrt-v4's BSDFs on an RTX 3090, finding the pairs on the RT cores and
crediting them in that kernel took 0.48 to 0.78 of the time of the kd walk crediting in its
visitor, in five of six measured cases, and the same time in the sixth. Both the find and the
credit's place changed there; the kd walk's own `find_pairs` (under NONE) feeds the same kernel,
and which find is faster varies with the scene, so time both.

## Checks

`cskref sppm` gates both styles: on S0's floor and at C1's points they agree within 1e-5
per pixel, and at C1's points their mean relative error against the exact irradiance is
within 4 standard errors plus Silverman's kernel-bias bound, r0²/8 · |∇²E| / E.
