# Conventions

This page states exactly what each number means when it passes between your renderer and the
library. The [tutorial](../tutorials/path-tracer.md) covers the common case. Come here when you
need the precise rule. A mistake in these conventions does not crash. It renders the wrong
brightness, so each section says what goes wrong.

Bracketed keys refer to the [references](references.md).

## A photon's flux

A photon's flux is the power it carries when it lands. With this definition, the sum that a
lookup computes is radiance, with nothing left to scale.

**At emission.** A light of power P that emits n photons gives each one P / n [Jen01c eq. 2.1].
Here n is every photon the pass emitted, whether it was stored or not. For any light and any
sampling scheme, the flux is

```
flux = emitted radiance × cos θ / (pdf of the point × pdf of the direction × n)
```

where θ is the angle between the direction and the light's normal. For the three common
lights, the formula reduces to the following.

| Light | Sampled | Flux |
|---|---|---|
| Point light of intensity I | A uniform direction | 4π I / n |
| Diffuse area light of radiance L and area A | A uniform point and a cosine-weighted direction | π L A / n |
| Distant light of irradiance E | A uniform point of a disc of radius R that covers the scene | π R² E / n |

**With several lights.** If you choose the light with probability p, divide by p as well.

**With a guide.** A guide chooses the light and the direction for you and reports the density
it used. [Guided emission](../guides/guiding.md) gives the flux for each kind of guide.

**Along the path.** At each scatter, multiply the flux by BSDF × |cos θ| / pdf, as you would a
camera path's throughput. Photons need two corrections that camera paths do not
([Tracing photons](#tracing-photons)).

The library stores your record as bytes and never interprets the flux, with two exceptions that
you opt into: the luminance weights for `csk::pick` (`csk::RecordLuminance`,
`csk::FluxLuminance`) and the medium functor `csk::HgMedium`. The flux can therefore be in any
colour space, as RGB in a `csk::Vec3f` or as spectral samples in a `csk::Spectrum<N>`
([Spectral rendering](../guides/spectral.md)).

## Directions

`csk::RgbPhoton::dir` is the direction the photon arrived from. It points away from the
surface, like the incident direction of a BSDF. A photon that travels along d stores −d.

## The BSDF takes no cosine

The estimate at a surface point is

```
radiance ≈ Σ  BSDF(photon direction, outgoing direction) × flux × weight
```

with no cosine factor. The reflection equation has a cosine, but the photons already contain
it. A surface tilted away from the light receives fewer photons per unit area, in exactly the
proportion of that cosine, so the two cancel [Jen01c eqs. 2.3 to 2.8]. If your BSDF function
returns BSDF × |cos θ|, divide the cosine out.

## Radii, kernels and weights

**Which photons a lookup finds.** A photon at distance d from the lookup point counts when
d² < r², where r is the photon's *kernel radius*. The kernel radius is the photon's own radius,
or `Query::r` if that is positive and smaller (`csk::kernel_radius`). The comparison is strict,
so a photon exactly at r is out.

| Photon's own radius | `Query::r` not set | `Query::r` finite and positive |
|---|---|---|
| Finite and positive | Found within its own radius | Found within the smaller of the two |
| 0 | Never found | Never found |
| Infinite | Never found, because its weight is 0 | Found within `Query::r` |

A map built with `Radius::per_query()` has only infinite radii. A lookup on it without a
finite, positive `Query::r` returns immediately and calls nothing.

**Kernels.** `csk::kernel(k, w, d², r)` returns w times a function that integrates to 1 over
the disc of radius r. The 1 / area of the density estimate is therefore inside it.

| Kernel | Value | Source |
|---|---|---|
| `Uniform` | w / (π r²) | [HJ09] |
| `Cone` | 3 w (1 − d/r) / (π r²) | Jensen's cone filter with k = 1 [Jen01c eqs. 2.10, 2.11] |
| `Biweight` | 3 w (1 − d²/r²)² / (π r²) | Silverman's biweight, as in [Jar08 eq. 22] |

**`csk::gather`** calls `visit(i, weight)` for each photon it finds. The weight is the kernel
times the [time kernel](#time). The estimate is Σ BSDF × flux × weight. A photon whose weight
is not finite is skipped.

**`csk::pick`** chooses one photon. Photon i is chosen with probability proportional to
kernel × `weight(i)` × time kernel, where `weight` is your function, for example the luminance
of the flux. It returns the photon's index and `Picked::scale`, the sum of those products
divided by `weight(index)`. The estimate BSDF × flux × scale has the same expected value as the
gather's sum [CK20 §6.1]. Your weight must be positive for every photon that contributes, or
that photon's light is lost.

**`csk::gather_knn`** ignores the photons' radii. It finds the k nearest photons within
`r_max`, calls `visit(i, d²)` for each, and returns the squared radius r² that holds them, or
`r_max`² if it found fewer than k. The estimate is Jensen's original one, Σ BSDF × flux /
(π r²) [Jen01c eq. 2.8], and here you divide by the area yourself.

**`csk::KList<K>`** is a visitor for `gather` that keeps at most K of the photons visited,
chosen uniformly, and replays them with weights scaled up to compensate [Kern23 §3.8]. The
replayed sum has the gather's expected value. Give each lookup a different `seed`.

**The candidate test.** `gather`, `gather_knn`, `gather_ray` and `pick` take an optional
`accept(i)`. A photon that it rejects is skipped before any weight or sum is formed, so the
weights of the photons that remain do not change.

## Tracing photons

A photon carries flux from the light, while a camera path carries radiance toward the camera.
The two scatter identically except in two cases, both described by Veach (1997) [Vea97 §3.7.6].

**Shading normals.** Where the shading normal differs from the geometric normal, multiply the
photon's flux by `csk::adjoint_shading_factor(wo, wi, ng, ns)` at the scatter [Vea97 §5.3].
`wo` points back along the photon's incoming ray, `wi` along its scattered ray, `ng` is the
geometric normal and `ns` the shading normal. Without the factor, bump-mapped and
smooth-shaded surfaces reflect the wrong amount of photon flux.

**Refraction.** When light crosses a refracting surface, its radiance changes by the square of
the relative index of refraction, because the same power is squeezed into a narrower cone of
directions or spread over a wider one. Flux does not change. Many BSDFs include this factor,
1 / η², when they evaluate a refraction, where η is the relative index of refraction along the
scattered direction. If yours does, multiply the photon's flux by
`csk::adjoint_refraction_scale(eta)`, which is η² [Vea97 §5.2]. Some renderers switch the
factor off for light paths instead. pbrt-v4 does, with `TransportMode::Importance`, and then
no correction is needed. Without either, a caustic on a surface inside the medium, such as the
floor of a pool, is wrong by η². Where the photon leaves the medium again, as through a glass
ball, the two factors cancel.

**Russian roulette.** To end photon paths without bias, let a photon survive a scatter with
probability `csk::roulette_survival(before, after)`, where the arguments are one scalar of its
flux before and after the scatter, such as the largest channel or the luminance. Divide a
survivor's flux by that probability. All stored photons then carry similar flux, which keeps
noise low [Jen01c §2.1.2].

## Path length

If your path tracer stops camera paths after a fixed number of bounces, photons must respect
the same limit, or the two methods render different sets of paths. A camera path that has used
j bounces may only collect photons that have used at most (limit − j).

Store each photon's bounce count in the deposit's `host_bits`, a 16-bit field that the library
keeps for you. Then reject photons that are too long in the lookup's candidate test.

```cpp
block.push({position, 0.0f, uint16_t(bounces)}, record);

auto short_enough = [&](uint32_t i) { return photons.host_bits(i) <= bounces_left; };
csk::gather(photons, csk::Query{point}, csk::Kernel::Uniform, visit, short_enough);
```

The photon tracer's own limit must be at least the largest number a camera path can have left.
A renderer that ends paths by Russian roulette alone needs none of this.

## Volume photons

These rules apply to photons stored inside a medium and gathered along camera rays with
`csk::gather_ray`. [Volumes](../guides/volumes.md) is the guide.

**The ray.** A `csk::RayQuery` is the segment o + t d for t0 ≤ t < t1, with d of unit length
and t0 ≥ 0. A photon counts when its projection onto the ray lies in that half-open interval
and its distance to the ray is below its kernel radius. Consecutive segments of one ray
therefore count each photon once.

**The radius.** A photon's kernel radius is its own, limited by r(t) = `r0` + `dr` × t when
those fields are set. A positive `dr` describes a cone that widens along the ray, and `r0` may
then be 0. On a `per_query` map, `r0` must be finite, and `r0` or `dr` above 0.

**The weight.** `visit(i, t, w)` receives the photon's position t along the ray and a weight w
from a two-dimensional kernel around the ray, times the time kernel [Jar08 eq. 21]. A
progressive radius for volume photons is therefore `Radius::global(r0, alpha, pass, 2)`
[PPB11 §4].

**The flux.** A volume photon's record must hold Φ / c. Φ is the power the photon carries when
it is stored. c is the density, per unit length, at which your photon walk stores photons.

| Your walk stores a photon | c |
|---|---|
| at each scattering event of an analog walk | σ_s |
| at every collision | σ_t |
| at collisions sampled with one channel's coefficients | that channel's coefficient, with Φ carrying each channel's transmittance ratio |

A record that holds Φ itself is wrong by the factor c.

**The medium.** For a homogeneous medium with a Henyey-Greenstein phase function,
`csk::HgMedium` computes what each photon adds besides w: flux × σ_s × transmittance from t0
to the photon × phase function. The transmittance from the camera to t0 remains yours.

**Compiler flags.** `gather_ray` relies on IEEE comparisons and correctly rounded division.
Do not compile the code that calls it with `-ffast-math`, `-ffinite-math-only`, or nvcc's
`--use_fast_math`.

## Time

For [motion blur](../guides/motion-blur.md), a deposit carries a `csk::PhotonTime`. Its `t` is
the time at which the photon path was traced, as a fraction of the shutter interval from 0 to 1.
Its `h` is the half width of the photon's kernel in time. Set h to 1 for a path that met nothing
that moves, and below 1 for a path that did. The build then chooses the width.

A lookup passes the camera path's time in `Query::time`, also as a fraction of the shutter. A
negative value, the default, means the lookup has no time, and every photon counts fully.

## Colour

The library assumes no colour space. Where it needs a luminance, for the weights of
`csk::pick`, you give the weights of your colour space in a `csk::Luminance`.
