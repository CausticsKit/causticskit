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
  `Uniform` is w / (π r²).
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
