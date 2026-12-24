# Stochastic progressive photon mapping

This guide shows how to build stochastic progressive photon mapping (SPPM) on CausticsKit. It is
for readers who know the method from its paper or from pbrt, and for readers who are about to
implement it. It assumes the [tutorial](../tutorials/path-tracer.md), whose photon tracer, map
build and gather it reuses.

## The method in plain words

The tutorial ends with progressive photon mapping. Each pass gives all photons one radius and
shrinks that radius on a fixed schedule. The schedule treats every pixel alike. A pixel inside a
bright caustic receives thousands of photons in each pass and could use a much smaller radius. A
pixel in a dim corner receives a few, and a smaller radius there only adds noise.

SPPM, by Hachisuka and Jensen in 2009 [HJ09], lets each pixel set its own pace. Each pixel keeps
a radius, a count of the photons it has received, and a sum of the light they carried. These
statistics come from the first paper on progressive photon mapping, which kept them for each
point that the camera sees [HOJ08]. Each pass has three steps.

1. **Camera pass.** Trace a camera path through each pixel to the first matte surface it
   reaches. That point is the pixel's *visible point* for this pass. The papers call it a hit
   point or a measurement point.
2. **Photon pass.** Trace photons from the lights. A photon that lands within the pixel's
   radius of its visible point counts for that pixel.
3. **Update.** Each pixel that received photons shrinks its radius and rescales its sum.

A pixel that receives many photons therefore sharpens quickly, and a pixel that receives few
stays smooth. Every radius approaches zero as the passes go on, so every pixel converges to the
correct radiance [HJ09 §3.2]. The method is called stochastic because a pixel draws a new
visible point in every pass. Its statistics then average over the pixel's area, the lens and
the shutter time.

The camera pass, the photon tracer and the BSDF remain yours. The library stores the photons or
the visible points, builds the map, and finds every photon within a pixel's radius of its
visible point (`csk::gather`). It also provides the update of step 3
(`csk::radius::sppm_update`) and a mask that drops photons no pixel can receive
(`csk::CullMask`).

## The pixel

`csk::radius::PixelState<S>` holds the three numbers that a pixel keeps for the whole render,
where `S` is your colour type. Add the two sums that one pass collects.

```cpp
struct Pixel : csk::radius::PixelState<csk::Vec3f> { // r, n and tau
    csk::Vec3f phi{}; // this pass: the sum of the photons' contributions
    uint32_t m = 0;   // this pass: the number of photons received
};
```

Set each pixel's `r` to the initial radius before the first pass, which may differ from pixel
to pixel. A photon's *contribution* is the camera path's throughput at the visible point, times
the BSDF there, times the photon's flux. The BSDF takes no cosine
([Conventions](../reference/conventions.md#the-bsdf-takes-no-cosine)).

At the end of each pass, update every pixel and clear its two sums.

```cpp
for (Pixel& p : px) {
    csk::radius::sppm_update(p, p.m, p.phi, 2.0f / 3.0f);
    p.phi = {};
    p.m = 0;
}
```

The last argument is SPPM's parameter α, between 0 and 1. A smaller α shrinks the radius
faster, and pbrt uses 2/3. For a pixel that received m photons whose contributions sum to phi,
the update is

```
new count    n' = n + α m
new radius   r' = r × sqrt(n' / (n + m))
new sum      τ' = (τ + phi) × r'² / r²
```

Only the share α of the new photons enters the count. The disc shrinks until, at the current
density of photons, it holds n' photons in place of n + m. The sum is rescaled to the smaller
disc. A pixel with m = 0 does not change.

After N passes, a pixel's radiance is its sum divided by the area of its disc and by the number
of passes.

```cpp
csk::Vec3f const L = p.tau / (static_cast<float>(N) * csk::pi<float> * p.r * p.r);
```

The divisor is the number of passes, not the number of photons. Each photon's flux already
contains the division by the number of photons in its pass
([Conventions](../reference/conventions.md#a-photons-flux)).

## Two ways to organise the lookup

Each pass must find every pair of a visible point and a photon that lie within the pixel's
radius of each other. Either side of the pair can go into the map.

- **The visible points style.** Store the visible points in the map, each with its pixel's
  radius. Then trace the photons, and let each photon find the pixels it lands in. pbrt's SPPM
  integrator works this way.
- **The photon storing style.** Store the photons in the map. Then let each pixel gather the
  photons around its visible point.

Both styles find the same pairs, so they render the same image. They differ in what they cost.

| | Visible points | Photon storing |
|---|---|---|
| The map holds | One visible point for each pixel | The photons of the pass |
| Memory grows with | The number of pixels | The number of photons stored in a pass |
| A pixel's sums are written by | The photon tracer's threads, with atomic adds | The pixel's own gather |
| Photons no pixel can receive | Cost a lookup that finds nothing | Can be culled before they are stored |
| The radius policy | `csk::Radius::deposited()` | `csk::Radius::per_query()` |

In its usual form, SPPM takes all indirect light from photons. If your renderer takes only its
caustics from photons, use the photon storing style. Such a renderer stores a photon only after
a specular bounce, so a pass stores few photons. By the table's second row its map is then
small, and by the fourth row the photons that no pixel can receive are never stored.

## The photon storing style

The objects are the tutorial's, plus a cull mask, which the next section explains.

```cpp
csk::PhotonDeposits<csk::RgbPhoton> deposits(dev);
csk::PhotonMap map(dev);
csk::CullMask mask(dev, r0); // r0: the largest radius of any pixel
csk::CullMaskView const cull = mask.view();
```

In the pass below, `vp[i]` is pixel `i`'s visible point, `beta[i]` is its camera path's
throughput there, and `bsdf(i, wi)` is the BSDF at the visible point for light arriving from
`wi`. These and `report`, your error handling, are your renderer's.

```cpp
// 1. Camera pass: fill vp[i] and beta[i] for every pixel.

// 2. Mark where photons can be received.
for (uint32_t i = 0; i < n_pixels; ++i)
    cull.mark(vp[i], px[i].r);

// 3. Photon pass, as in the tutorial, except for the test before each push:
//        if (cull.keeps(x)) block.push({x}, {wi, flux});

// 4. Build the map. The photons get no radius, because each gather brings its own.
if (!map.build(deposits, csk::Radius::per_query()) || !mask.clear())
    return report(dev);
auto const view = map.view<csk::RgbPhoton>();

// 5. Each pixel gathers the photons within its radius.
for (uint32_t i = 0; i < n_pixels; ++i)
    csk::gather(view, csk::Query{vp[i], 0.0f, px[i].r}, csk::Kernel::Uniform,
                [&](uint32_t j, float) {
                    px[i].phi = px[i].phi + beta[i] * bsdf(i, view[j].dir) * view[j].flux;
                    ++px[i].m;
                });

// 6. Update every pixel.
```

Two things differ from the tutorial's gather. The third field of `csk::Query` is the radius of
this lookup, which a map built with `Radius::per_query()` requires. The lambda ignores its
second argument, the kernel weight 1 / (π r²), because SPPM divides by the disc's area once, at
the end. Each pixel writes only its own sums, so the loops of steps 2 and 5 can run on all
threads without locks.

## Culling photons

In the photon storing style, many photons land where no visible point can reach them. Photon
culling, from Kern, Brüll and Grosch in 2023 [Kern23 §3.7], drops those photons before they are
stored. A `csk::CullMask` is a small hash grid with one bit for each cell. `mark` sets the bits
around a visible point, `keeps` tests the bit at a photon's position, and `clear` resets the
mask for the next pass.

Culling leaves the image unchanged only when both of the following hold.

1. **Every lookup point is known before the photons are stored.** SPPM qualifies, because its
   camera pass comes first. A path tracer that traces its photons first and looks them up
   wherever its camera paths arrive later does not.
2. **The radius policy does not depend on which photons are stored.** `Radius::per_query()`,
   `Radius::global()` and `Radius::deposited()` qualify. `Radius::knn()` never does. It sets a
   photon's radius from the distance to its neighbours, so removing the neighbours enlarges the
   radii of the photons that remain.

Three rules apply when you use it.

- **Mark each visible point where it lies, with the radius of its gather.** The mask is
  not a test against the camera's view frustum. A point seen in a mirror or through glass is
  marked at its own position [Kern23 §3.7].
- **Make the mask with the largest radius of any lookup.** SPPM's radii only shrink, so the
  largest initial radius serves for the whole render.
- **Clear the mask in every pass.** Old marks keep photons that no pixel can receive any more.

The test is conservative. Several cells can share one bit, so the mask sometimes keeps a photon
that no pixel can reach, and it never drops one that a pixel can reach. `mark` and `keeps` are
safe to call from any number of threads at once.

Culling pays where it removes many photons. Kern, Brüll and Grosch report render iterations 10
to 20% faster on their larger scenes, and 6% slower on a small scene where few photons are
culled [Kern23 §4.5, Table 4].

## The visible points style

Here the map holds the visible points, and each deposit's record is the index of its pixel.

```cpp
csk::PhotonDeposits<uint32_t> deposits(dev);
csk::PhotonMap map(dev);
```

Each pass stores the visible points and builds the map before it traces any photon.

```cpp
// 1. Camera pass: fill vp[i] and beta[i] for every pixel.

// 2. Store each visible point with its pixel's radius.
{
    auto block = deposits.block(0);
    for (uint32_t i = 0; i < n_pixels; ++i)
        block.push({vp[i], px[i].r}, i);
}

// 3. Build the map. Each point keeps the radius it was stored with.
if (!map.build(deposits, csk::Radius::deposited()))
    return report(dev);
auto const view = map.view<uint32_t>();
```

The photon pass follows. Where the tutorial's photon tracer stores a photon, this one looks up
the visible points. The code below handles a photon that lands at `x` with flux `flux`,
arriving from `wi`.

```cpp
// 4. In the photon tracer.
csk::gather(view, csk::Query{x}, csk::Kernel::Uniform, [&](uint32_t j, float) {
    uint32_t const i = view[j]; // the pixel of visible point j
    px[i].phi = px[i].phi + beta[i] * bsdf(i, wi) * flux;
    ++px[i].m;
});

// 5. After the photon pass, update every pixel.
```

This query carries no radius. Over a map built with `Radius::deposited()`, it finds every
stored point whose own radius reaches `x`, which are the pixels that the photon counts for.

If you trace photons on several threads, two photons can reach one pixel at the same time. Make
the additions to `phi` and `m` atomic, as pbrt does.

## Larger passes and the GPU

**Passes larger than memory.** In the photon storing style, the photons of one pass may not
fit in memory. `PhotonMap::run_passes` then replaces steps 3 to 5. It traces, builds and
gathers over consecutive ranges of the pass's photons
([Threads, memory and errors](threads-memory-errors.md)). The sums `phi` and `m` accumulate
across the ranges, so mark the mask before the call, and clear it and update the pixels once
after it. A photon's flux is still divided by the photons of the whole pass, not of its
range.

**On a GPU.** Both styles run with the photons and the pixels in device memory
([GPU rendering](gpu.md)). The cull mask's view works in device code, and `mask.clear()` is
queued without waiting, so call it before the launch that marks. A map built with
`Radius::per_query()` has no OptiX structure. Look it up with `find_pairs`, or with the tree walk
under `CSK_GPU_ACCEL_NONE`. In the visible points style, the photon tracer can store its
photons with radius 0 in a GPU store, and `find_pairs` over the map of visible points then
lists every pair. In such a pair, the query is the photon and the deposit is the visible point.

## Check your work

SPPM changes how the image converges, not what it converges to.

1. **Against path tracing.** Render one scene for a long time with SPPM and with a path tracer,
   and compare the mean brightness of the images and of regions within them. Use a scene that
   the path tracer converges on, for example one with a large light.
2. **Between the styles.** If you implement both, give them the same photons and the same
   visible points. They find the same pairs and add them in another order, so their pixels
   agree up to rounding. The library's own comparison allows a relative difference of 1e-5.
3. **Against a known answer.** At a point where you know the exact irradiance E, the blur that
   remains after a finite number of passes is bounded. To leading order, its relative error is
   at most r0² / 8 × |∇²E| / E, where r0 is the initial radius and ∇²E is the Laplacian of the
   irradiance [Sil86].

The library's consistency suite implements both styles and runs checks 2 and 3
([Testing](../development/testing.md)). The [CausticsKit fork of
pbrt-v4](https://github.com/CausticsKit/pbrt-v4) has both styles in pbrt's `SPPMIntegrator`, in
`src/pbrt/cpu/integrators.cpp`.

## Details

The [API reference](../reference/api.md) has every signature. The bracketed keys are listed in
[References](../reference/references.md).

- **The radius test is strict.** A photon at distance d counts when d² < r². pbrt tests
  d² ≤ r², which differs only for a photon exactly on the boundary.
- **A pixel without a visible point** skips its mark, its gather and its deposit for that pass.
  Over a per-query map, a gather whose `Query::r` is not finite and above 0 finds nothing. A
  deposit with radius 0 is never found, and one with a negative or NaN radius makes the build
  fail.
- **`phi` contains the throughput.** `sppm_update` performs pbrt's update
  (*Physically Based Rendering*, third edition, section 16.2) and expects the sum of throughput
  × BSDF × flux.
- **Your own pixel struct.** `sppm_update(r, n, tau, m, phi, alpha)` takes the fields directly.
  The colour type needs `S + S`, `S * F` and `S / F`, where `F` is the float type of `r` and
  `n`. A double-precision renderer uses `PixelState<S, double>`, with a colour type `S` of
  doubles.
- **Motion blur.** Trace the photons and the camera paths of one pass at one time, and draw a
  new time for each pass, as pbrt-v4 does. A store that keeps a time for each deposit builds
  only with `Radius::knn()`, which neither style uses.
