# Conventions

What the library's numbers mean and what a host must supply, for OpenCaustics 0.2.
These are the places an integration goes wrong without a crash. Sources are cited as in
PLAN.md 1; Jen01c is Jensen, Christensen and Suykens, *A Practical Guide to Global
Illumination using Photon Mapping*, SIGGRAPH 2001 Course 38.

## A deposit's flux

The runtime keeps records as bytes and never reads them, and in the core only
`oc::RecordLuminance` and `oc::FluxLuminance` (pick weights) and `oc::HgMedium` (a beam
functor) read a flux. For the estimates below to give radiance, a deposit's flux is its
photon's power when it lands:

- a light of power P emitting n photons gives each P / n [Jen01c eq. 2.1], n counting
  every photon the pass emitted, stored or not;
- a light that `Power` chose with probability `oc::guide::Sample::density` gives
  P / (density · n), P being the light's emission over the host's position and direction
  pdfs as pbrt-v3's SPPM computes it (`ocref`'s `trace`: 4π I for a point light);
- for `Pairs`, the host multiplies its light's intensity (local) or power (infinite) by
  `oc::guide::Aim::power_scale` and divides by n (PLAN.md 4.3);
- the path's throughput then multiplies it at each scatter (Adjoint scattering).

`oc::RgbPhoton::dir` is the direction the photon arrived from, pointing away from the
surface like a BSDF's incident direction: `ocref` stores −d for a photon travelling
along d.

## The cosine side

Jen01c 2.3.1 writes reflected radiance with the cosine (eq. 2.3), and the flux per area
that photons represent carries the same cosine (eq. 2.4), so the two cancel (eq. 2.5).
The estimate therefore takes the BSDF f alone (eq. 2.8): L ≈ Σ f(x, ω_p, ω) Φ_p / (π r²).
A host whose BSDF evaluation returns f · |cos θ_i| divides that cosine out. pbrt-v3's
SPPM multiplies a photon's flux by `bsdf->f(wo, wi)` alone, the same way.

## Kernel weights and `Picked::scale`

In `oc::pick` and `oc::gather`, a photon at distance d from the query point counts when
d² < r², strictly, r being its kernel radius: its own radius, clipped to `Query::r` when
that is > 0 (`oc::kernel_radius`). So a photon exactly r away is out, and a radius of 0
is never found. An infinite radius (`Knn`'s cap at its default, or a deposited +inf) is
found by every query with r > 0, at radius r, and gets weight 0 from a query without one.

- `oc::kernel(k, w, d², r)` is w times a kernel that integrates to 1 over the disc of
  radius r, so it includes the estimate's 1 / area: `Cone` is 3 w (1 − d/r) / (π r²),
  Jensen's cone filter with k = 1 and its normalisation [Jen01c eqs. 2.10–2.11];
  `Uniform` is w / (π r²); `Biweight` is 3 w (1 − d²/r²)² / (π r²), Silverman's 2D
  biweight as Jar08 eq. 22 uses it (core only: `OCKernel` has no biweight).
- `oc::gather` calls `visit(i, weight)` with the kernel times the time kernel. The
  estimate is Σ f · flux_i · weight, with nothing more to divide.
- `oc::pick` chooses photon i with probability kernel × `weight(i)` × time kernel over
  their sum [CK20 6.1], and `Picked::scale` is that sum over `weight(index)`. The
  estimate f · flux · scale then has the gather's as its mean (test
  `PhotonMap.PickAveragesToTheGather`). A photon with `weight(i)` = 0 is never picked,
  so the weight must be positive wherever a photon contributes.
- `oc::gather_knn` ignores the photons' radii: it keeps the k photons nearest the query
  with d² < `r_max`², the search shrinking to the farthest kept one's distance once it
  holds k [Jen01c 2.3.4], visits each with its d², and returns the r² that holds them
  (`r_max`² with fewer than k), r being the radius of Jensen's estimate (eq. 2.8).
- `oc::KList<K>{seed}`, as the visitor of `oc::gather` or `oc::optix::gather`, keeps
  min(n, K) of the n photons visited, each with probability min(n, K) / n [Kern et al.
  2023 sec. 3.8], and `replay(visit)` calls `visit(i, weight)` for each, the weight being
  the gather's times n / min(n, K). The estimate Σ f · flux · weight over the replay has
  the gather's as its mean, and is the gather's for n ≤ K (tests `KList.*`). `seed` is
  the host's, distinct for each lookup, e.g. from its pixel and pass.
- The candidate test `accept(i)` runs before a photon enters any of these, so a
  rejection biases neither the pick's sum, the k nearest, nor a list's n.

## Volume points

`oc::gather_ray` is the beam radiance estimate [Jar08 §3.4–4]: a camera ray's segment
gathers the volume photons of a second `PhotonMap`, deposited at medium scatter vertices.

- `RayQuery` is o + t d with d unit length, and t0 ≥ 0. A photon counts when its
  projection tᵢ = (xᵢ − o)·d is in [t0, t1), the cylinder of Jar08 eq. 18, so segments that
  tile a ray count each photon once. (`beam::Query`'s window is closed, as mr-sanders'.)
- Its kernel radius is its own, clipped as `Query::r` clips, by r(tᵢ) = r0 + dr tᵢ with
  dr ≥ 0: a cone from a ray differential when dr > 0 [Šik25 §4.1], which then needs r0 > 0.
  r0 = dr = 0, or r0 = +inf, leaves the photons' radii (`Knn`'s are Jar08 §4's).
- `visit(i, tᵢ, w)`: w is a 2D kernel at the photon's distance to the ray (Jar08 §3.4:
  the estimate already integrates along the ray), times the time kernel. A progressive
  radius is therefore `Radius::global(r0, alpha, pass, 2)` [PPB11 §4]; a beam's, whose
  kernel is 1D, is the host's `beam::Header::radius`, `oc::radius::global(r0, alpha,
  pass, 1)` [PPB11 eqs. 16–17].
- A record's flux is Φ / c, Jar08 eq. 21's αᵢ / N: Φ is the photon's power arriving at
  the deposit, as the host's walk carries it, and c the density per unit length at which
  the walk deposits:
  - c = σ_s for an analog walk that deposits at scatter events [Šik25 §4.2];
  - c = σ_t for one that deposits at every collision;
  - when the walk samples distances with channel 0's coefficients (pbrt-v4
    `VolPathIntegrator`), c is channel 0's and Φ carries each channel's Tr_c / Tr_0.

  A record of Φ itself is wrong by c.
- `oc::HgMedium`'s `operator()(RgbPhoton, t, RayQuery)` is the rest of eq. 21 for a
  homogeneous medium: flux · σ_s · exp(−σ_t (t − t0)) · HG between the photon's arrival
  and the camera. The estimate is Σ w · that; the camera's transmittance to t0 is the
  host's. `sigma_cull` applies to beams only.
- Volume points credit visibility as surface picks do, to `guide::Channel::Surface`
  (PLAN.md 3.1).
- `gather_ray` is core only; a C host reaches it through the C++ headers, as `pick`.
- Along a segment with t1 = +inf, a range whose box is unbounded toward d is never pruned
  (its grown radius is infinite there), so a view filled by hand takes its box from
  `ocPhotonMapGetBounds`, as `PhotonMap::view` does. The default infinite box gave 25 times
  the candidates (2¹⁸ uniform photons, r = 0.01, rays over [0, +inf)).
- `gather_ray` finds every photon only under IEEE compares and correctly rounded division
  [Ize13 §3]: not with `-ffast-math` or `-ffinite-math-only`, nor nvcc's `--use_fast_math`
  (mr-sanders' module flag), whose `--prec-div=false` approximates 1 / d.

## Adjoint scattering

A photon scatters by the adjoint BSDF [Vea97 3.7.6]. At each scatter its throughput
takes f · |cos θ_i| / pdf, the cosine at the shading normal, as pbrt-v3's SPPM walk
does, and then:

- where the shading normal differs from the geometric one, times
  `oc::adjoint_shading_factor(wo, wi, ng, ns)` [Vea97 5.3; pbrt-v3 `CorrectShadingNormal`],
  wo pointing back along the incoming ray and wi along the scattered one;
- through a refraction, a BSDF written for radiance divides by η², which flux must not:
  multiply its value by `oc::adjoint_refraction_scale(eta)` = η², η the relative index
  along the scattered direction [Vea97 5.2; pbrt-v4 `bxdfs.cpp`];
- Russian roulette: the photon survives with probability
  `oc::roulette_survival(before, after)`, a scalar of its throughput before and after
  the scatter (the largest channel, or the luminance), and a survivor divides its
  throughput by it [Jen01c 2.1.2].

`ocref`'s `walk_photon` shows the first and the last at a mirror.

## Determinism

- Photon map builds (node order, radii, reach, time widths) and beam maps' time widths
  are bitwise the same for any thread count and with a host dispatcher, given the same
  deposits in the same blocks, each in the same order: a build joins blocks in
  increasing index (tests `PhotonMap.SameMapWhateverTheThreads`,
  `Beams.TimeWidthsMatchMrSandersOnAnyThreads`). So a host assigns photons to blocks by
  index, not by thread.
- Credits add in fixed point, so the guide's update does not depend on their order or
  threads (`Guide.CreditOrderDoesNotMatter`).
- Lookups are the core's templates compiled into the host, so their bits follow the
  host's flags (`-ffast-math`, FMA contraction) and the calling thread's floating-point
  mode (FTZ/DAZ). The runtime's own tasks set FTZ/DAZ and restore the caller's mode.
- A beam gather visits beams in Embree's order, which is unspecified. A host that sums
  with `oc::FixedSum` (fixed point) gets a sum that does not depend on it.
- A `KList` is a function of its seed and the visit order: fixed on the CPU, and on the
  GPU only as far as OptiX's any-hit order repeats.
- GPU devices (M3): bitwise run to run will be a tested property, not a guarantee; xpu
  and multi-GPU results are statistical only (PLAN.md 7).
