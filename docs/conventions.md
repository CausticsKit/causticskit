# Conventions

What the library's numbers mean and what a host must supply, for CausticsKit 0.6.
These are the places an integration goes wrong without a crash. Bracketed keys are in
[references](references.md).

## A deposit's flux

The runtime keeps records as bytes and never reads them, and in the core only
`csk::RecordLuminance` and `csk::FluxLuminance` (pick weights) and `csk::HgMedium` (a beam
functor) read a flux. These and the records take RGB as a `Vec3f` or N spectral samples as a
`csk::Spectrum<N>`: `csk::SpectralPassPhoton<N>` holds a flux at its pass's wavelengths,
`csk::SpectralPhoton<N>` its own wavelengths too ([spectral.md](spectral.md)). For the
estimates below to give radiance, a deposit's flux is its photon's power when it lands:

- a light of power P emitting n photons gives each P / n [Jen01c eq. 2.1], n counting
  every photon the pass emitted, stored or not;
- a light that `Power` chose with probability `csk::guide::Sample::density` gives
  P / (density · n), P being the light's emission over the host's position and direction
  pdfs as pbrt-v3's SPPM computes it (4π I for a point light);
- for `Pairs`, the host multiplies its light's intensity (local) or power (infinite) by
  `csk::guide::Aim::power_scale` and divides by n;
- the path's throughput then multiplies it at each scatter (Adjoint scattering).

`csk::RgbPhoton::dir` is the direction the photon arrived from, pointing away from the
surface like a BSDF's incident direction: −d for a photon travelling along d.

## The cosine side

Jen01c 2.3.1 writes reflected radiance with the cosine (eq. 2.3), and the flux per area
that photons represent carries the same cosine (eq. 2.4), so the two cancel (eq. 2.5).
The estimate therefore takes the BSDF f alone (eq. 2.8): L ≈ Σ f(x, ω_p, ω) Φ_p / (π r²).
A host whose BSDF evaluation returns f · |cos θ_i| divides that cosine out. pbrt-v3's
SPPM multiplies a photon's flux by `bsdf->f(wo, wi)` alone, the same way.

## Kernel weights and `Picked::scale`

In `csk::pick` and `csk::gather`, a photon at distance d from the query point counts when
d² < r², strictly, r being its kernel radius: its own radius, clipped to `Query::r` when
that is > 0 (`csk::kernel_radius`). So a photon exactly r away is out, and a radius of 0
is never found. An infinite radius (`Knn`'s cap at its default, or a deposited +inf) is found
by every query with a finite r > 0, at radius r, and gets weight 0 from a query without one.
A `Radius::per_query()` map's radii are all +inf, so there a query without one returns at once
with nothing found (`PhotonMapView::per_query`), and `pick` never calls `seen`.

- `csk::kernel(k, w, d², r)` is w times a kernel that integrates to 1 over the disc of
  radius r, so it includes the estimate's 1 / area: `Cone` is 3 w (1 − d/r) / (π r²),
  Jensen's cone filter with k = 1 and its normalisation [Jen01c eqs. 2.10–2.11];
  `Uniform` is w / (π r²); `Biweight` is 3 w (1 − d²/r²)² / (π r²), Silverman's 2D
  biweight as Jar08 eq. 22 uses it (core only: `CSKKernel` has no biweight).
- `csk::gather` calls `visit(i, weight)` with the kernel times the time kernel. The
  estimate is Σ f · flux_i · weight, with nothing more to divide.
- `csk::pick` chooses photon i with probability kernel × `weight(i)` × time kernel over
  their sum [CK20 6.1], and `Picked::scale` is that sum over `weight(index)`. The
  estimate f · flux · scale then has the gather's as its mean (test
  `PhotonMap.PickAveragesToTheGather`). A photon with `weight(i)` = 0 is never picked,
  so the weight must be positive wherever a photon contributes.
- `csk::gather_knn` ignores the photons' radii: it keeps the k photons nearest the query
  with d² < `r_max`², the search shrinking to the farthest kept one's distance once it
  holds k [Jen01c 2.3.4], visits each with its d², and returns the r² that holds them
  (`r_max`² with fewer than k), r being the radius of Jensen's estimate (eq. 2.8).
- `csk::KList<K>{seed}`, as the visitor of `csk::gather` or `csk::optix::gather`, keeps
  min(n, K) of the n photons visited, each with probability min(n, K) / n [Kern et al.
  2023 sec. 3.8], and `replay(visit)` calls `visit(i, weight)` for each, the weight being
  the gather's times n / min(n, K). The estimate Σ f · flux · weight over the replay has
  the gather's as its mean, and is the gather's for n ≤ K (tests `KList.*`). `seed` is
  the host's, distinct for each lookup, e.g. from its pixel and pass.
- The candidate test `accept(i)` runs before a photon enters any of these, so a
  rejection biases neither the pick's sum, the k nearest, nor a list's n.

## Volume points

`csk::gather_ray` is the beam radiance estimate [Jar08 §3.4–4]: a camera ray's segment
gathers the volume photons of a second `PhotonMap`, deposited at medium scatter vertices.

- `RayQuery` is o + t d with d unit length, and t0 ≥ 0. A photon counts when its
  projection tᵢ = (xᵢ − o)·d is in [t0, t1), the cylinder of Jar08 eq. 18, so segments that
  tile a ray count each photon once. (`beam::Query`'s window is closed.)
- Its kernel radius is its own, clipped as `Query::r` clips, by r(tᵢ) = r0 + dr tᵢ with
  dr ≥ 0: a cone from a ray differential when dr > 0 [Šik25 §4.1], which then needs r0 > 0.
  r0 = dr = 0, or r0 = +inf, leaves the photons' radii (`Knn`'s are Jar08 §4's); a per-query
  map's r0 must be finite and > 0, as its `Query::r`.
- `visit(i, tᵢ, w)`: w is a 2D kernel at the photon's distance to the ray (Jar08 §3.4:
  the estimate already integrates along the ray), times the time kernel. A progressive
  radius is therefore `Radius::global(r0, alpha, pass, 2)` [PPB11 §4]; a beam's, whose
  kernel is 1D, is the host's `beam::Header::radius`, `csk::radius::global(r0, alpha,
  pass, 1)` [PPB11 eqs. 16–17], at p0. It grows by `cone_slope` along the beam, as the
  photon's cone [CK20 eq. 5], and is never narrower than the map's `pixel_footprint`, the
  angle a pixel subtends at the eye [CK20 §6.2.1] (`csk::beam::width`).
- A record's flux is Φ / c, Jar08 eq. 21's αᵢ / N: Φ is the photon's power arriving at
  the deposit, as the host's walk carries it, and c the density per unit length at which
  the walk deposits:
  - c = σ_s for an analog walk that deposits at scatter events [Šik25 §4.2];
  - c = σ_t for one that deposits at every collision;
  - when the walk samples distances with channel 0's coefficients (pbrt-v4
    `VolPathIntegrator`), c is channel 0's and Φ carries each channel's Tr_c / Tr_0.

  A record of Φ itself is wrong by c.
- `csk::HgMedium`'s `operator()(RgbPhoton, t, RayQuery)` is the rest of eq. 21 for a
  homogeneous medium: flux · σ_s · exp(−σ_t (t − t0)) · HG between the photon's arrival
  and the camera. The estimate is Σ w · that; the camera's transmittance to t0 is the
  host's. `sigma_cull` applies to beams only.
- Volume points credit visibility as surface picks do, to `guide::Channel::Surface`.
- `gather_ray` is core only; a C host reaches it through the C++ headers, as `pick`.
- Along a segment with t1 = +inf, a range whose box is unbounded toward d is never pruned
  (its grown radius is infinite there), so a view filled by hand takes its box from
  `CSKPhotonMapData`, as `PhotonMap::view` does. The default infinite box gave 25 times
  the candidates (2¹⁸ uniform photons, r = 0.01, rays over [0, +inf)).
- `gather_ray` finds every photon only under IEEE compares and correctly rounded division
  [Ize13 §3]: not with `-ffast-math` or `-ffinite-math-only`, nor nvcc's `--use_fast_math`,
  whose `--prec-div=false` approximates 1 / d.

## Adjoint scattering

A photon scatters by the adjoint BSDF [Vea97 3.7.6]. At each scatter its throughput
takes f · |cos θ_i| / pdf, the cosine at the shading normal, as pbrt-v3's SPPM walk
does, and then:

- where the shading normal differs from the geometric one, times
  `csk::adjoint_shading_factor(wo, wi, ng, ns)` [Vea97 5.3; pbrt-v3 `CorrectShadingNormal`],
  wo pointing back along the incoming ray and wi along the scattered one;
- through a refraction, where the host's BSDF divides radiance by η², flux must not:
  multiply its value by `csk::adjoint_refraction_scale(eta)` = η², η the relative index
  along the scattered direction [Vea97 5.2; pbrt-v4 `bxdfs.cpp`]. pbrt-v4's divides only in
  `TransportMode::Radiance`, so photons it evaluates in `Importance` take no factor;
- Russian roulette: the photon survives with probability
  `csk::roulette_survival(before, after)`, a scalar of its throughput before and after
  the scatter (the largest channel, or the luminance), and a survivor divides its
  throughput by it [Jen01c 2.1.2].

`tests/cskref/s0.h`'s `walk_photon` shows the first and the last at a mirror.

## Determinism

- Photon map builds (node order, radii, reach, time widths) and beam maps' times are bitwise
  the same for any thread count and with a host dispatcher, whatever order it runs the tasks
  in, given the same deposits in the same blocks, each in the same order: a build takes
  blocks in increasing index (tests `PhotonMap.SameMapWhateverTheThreads`,
  `Beams.TimesAreTheHosts`, whose dispatchers include one that runs the tasks last first and
  one that shuffles them). So a host assigns photons to blocks by index, not by thread.
- Credits add in fixed point, stopping at 2^64 - 1, so the guide's update does not depend
  on their order or threads (`Guide.CreditOrderDoesNotMatter`; at 2^64 - 1,
  `Credit.SumsDoNotDependOnOrderOrThreads`; saturating, `Guide.CreditsAndSumsSaturate` and
  `GpuGuide.CreditsAndCollectsSaturate`).
- Lookups are the core's templates compiled into the host, so their bits follow the
  host's flags (`-ffast-math`, FMA contraction) and the calling thread's floating-point
  mode (FTZ/DAZ). The runtime's own tasks set FTZ/DAZ and restore the caller's mode
  (`Device/Tasks.RunEveryIndexWithFtz`). A beam gather tests in the calling thread's mode
  too, against each beam's unit direction and length as its build made them (FTZ/DAZ):
  they are `beam::hit`'s unless a component of the beam's ends, extent or direction is
  subnormal.
- A beam map cuts each beam into pieces k of their start's widths long, its primitives:
  16 under the CPU's BVH and 8 under OptiX's, the least render times measured.
  A hit counts in the piece whose [s0, s1) holds its s, the first piece starting at −inf
  and the last ending at +inf, so the cut changes a lookup's speed, not what it finds
  (`PhotonBeams.GatherMatchesBruteForce`, `OptixTest.BeamsThroughAnUploadedGas`).
- A beam gather visits beams in its BVH's order, which is unspecified. A host that sums
  with `csk::FixedSum` (fixed point) gets a sum that does not depend on it
  (`FixedSum.ExactWhateverTheOrder`).
- `csk::gather` visits a query's photons in an order fixed for a version of the library,
  not across versions: from 0.5 its kd walk tests ranges of up to 16 nodes one by one,
  and finds the same photons in another order (`PhotonMap.WalkFindsTheSameAtAnyScan`,
  `PhotonMap.WalkVisitsTheSameInOrder`). A host that sums a query's visits in float, as
  SPPM's photon-storing style does a pixel, gets sums that differ by rounding between
  such versions; a `FixedSum` does not.
- A `KList` is a function of its seed and the visit order: fixed on the CPU for a
  version, as that order is, and on the GPU only as far as OptiX's any-hit order repeats.
- A map built on the device in kd order (a GPU map's build: under NONE, or for Knn
  radii) is `cskPhotonMapBuild`'s over the same deposits, but for the order within a leaf,
  the side of deposits equal along a split's axis, and where coordinates or extents are
  subnormal (the CPU build runs with FTZ and DAZ, `src/fp_env.h`): a walk finds the same
  photons in another order, each with the CPU build's radius and time width, Knn's and the
  widths' under "Bits" below (`GpuKdOrder.IsTheCpuBuildsOnTheDevice`,
  `GpuPhotonMap.BuildsTimeWidthsOnTheDevice`).
- On a GPU, `PhotonDeposits` keeps a wave's deposits in slot order, whichever thread stored
  first (`GpuDeposits.KeepsFiniteStoredSlotsInOrderAcrossWaves`), and `BeamDeposits` a
  wave's beams in key order, those of equal keys in any order
  (`GpuBeams.KeepsKeyOrderAcrossWaves`); lookups are under GPU's "Bits" below. One GPU
  repeats its bits run to run in a test (`OptixTest.OneGpuRepeatsItsBits`: Compact's
  store, device builds, the kd walk, and OptiX lookups in IEEE and fast-math modules), not
  as a guarantee, since OptiX documents neither build determinism nor any-hit order; xpu
  and multi-GPU results are statistical only.
- The kd walk's miscompile check, `OptixTest.KdWalkOnTheDeviceMatchesTheCpuAndTheGas`,
  runs at OptiX's level 0 and its default: `-fmad=false` modules find the CPU's photons
  bitwise. A fast-math raygen finds them at both levels but pairs whose d² is within
  24·2⁻²⁴ r² of r², which its contractions of d² and its approximate `sqrtf` and division
  in the cone's weight may decide either way (the test derives the bound), and its picks
  follow the gather's weights.

## GPU

On a GPU device the runtime keeps maps, guides, photon and beam stores and
cull masks in device memory. The host's device code reaches them through views in its launch
params, and its OptiX programs call `csk::optix`'s bodies (`optix_programs.h`).

### Devices and calls

- A GPU device is one CUDA device (`CSKGpuDeviceDesc::cuda_device`), one context (the
  host's `cuda_context`, or the device's primary context, retained) and one stream (the
  host's `stream`, or the legacy default stream). A call that does CUDA work makes that
  context current, queues its work on that stream and restores the caller's context.
  Two devices may share a GPU.
- `cuda_device` is CUDA's ordinal, in `CUDA_DEVICE_ORDER`: fastest first by default, not
  `nvidia-smi`'s PCI order (on the test machine, with an RTX 4070 Laptop and an
  RTX 3090, CUDA's 0 is the 3090 and `nvidia-smi`'s the 4070). Find a GPU by its UUID
  (`cudaDeviceProp::uuid`, `nvidia-smi -L`, `CUDA_VISIBLE_DEVICES=GPU-<uuid>`).
- The optional parent is a CPU device. It is retained, its error callback serves when the
  desc gives none, and its budget accounts for the host copies GPU objects keep
  (`cskGuideCollect`'s, `cskPhotonDepositsDownload`'s, `cskBeamDepositsDownload`'s). The GPU
  device's own budget counts device memory; `CSK_MEMORY_BUDGET_AUTO` is the free memory
  less 225 MiB, plus what the device holds, so that its room is the free memory less
  225 MiB. A call its object's device cannot do fails with `CSK_ERROR_INVALID_OPERATION`;
  a CPU map's `knn_device` finds its `Knn` radii on a GPU device. CPU maps, guides and
  stores of any CPU device go to and from its objects.
- A host with its own device allocator (a pool, whose cached blocks AUTO sees as used) passes
  it as `CSKGpuDeviceDesc::alloc` and `free`, called on the desc's `stream` for every device
  buffer, with `memory_budget` 0: the device only counts bytes (`memory.bytes`), and a NULL
  fails the call with `CSK_ERROR_OUT_OF_MEMORY`, but a find, or a `run_passes` build under any
  radius but `Knn`, retries half its batch and keeps that size for later calls. Between calls a
  map keeps its buffers until its clear or release (its pick pipeline until release); a store,
  guide, cull mask or `GpuPairs` keeps its own until release, the pairs' buffer grown by finds
  (doubling where the allocator allows, else to the exact need) and never shrunk.
- When they queue work, these wait for the stream (`cudaStreamSynchronize`) before they
  return: `cskNewPhotonDeposits`, `cskNewBeamDeposits`, `cskNewCullMask`, the uploads, the
  builds, a CPU `Knn` build's `knn_device`, `cskGuideCollect`, `cskGuideUpdate` and `Reset` (for
  the table's integral), both maps' Download and CopyFrom, both stores' Compact and
  Download, and each search of `cskPhotonMapFindPairs` and `cskBeamMapFindPairs`, for its
  pairs' count. `cskGuideDiscard`, both stores' Clear, `cskCullMaskClear` and
  `cskPhotonMapPick` queue their work and return, but for a map's first OptiX pick,
  whose pipeline waits. A map's clear queues none, though its free may wait for the device
  (below). A pairs object, or a map that has picked under an IAS or GAS, waits for the
  stream at its release, so it may be released with work queued.
  The Get calls make no CUDA call, nor does a call with nothing to do: an upload, download
  or copy at the map's generation, a guide upload with nothing to copy, a deposits' Compact
  of 0, an empty store's Download, a Collect or Discard without feedback tables. A beams'
  Compact always makes one: it reads the wave's count.
- Compact, Collect, a guide's Update and Reset and the builds read what device code wrote
  once the work queued on the device's stream before them is done; the host orders other
  streams' work first.
- A call that finds a CUDA error pending that is not the library's does nothing and fails
  with `CSK_ERROR_DEVICE`, leaving the error to its owner; releases and map clears still
  free, a GPU guide's build still empties it, and a CPU map's `knn_device`, which only
  helps, warns its map's device of this or any failure there and finds the radii on the
  CPU. The library consumes its own errors, and a sticky fault fails every later call that
  makes a CUDA call (`GpuDevice.LeavesAnErrorNotItsOwn`,
  `GpuFault.ReleasesEveryObjectAfterAStickyFault`). The library links CUDA's shared runtime,
  so the rule sees the host's errors where the host's CUDA code links it too (CMake's default
  is the static one).
- Calls on one object must not overlap, but for picks in one map, whose launches a lock
  orders; separate objects may be used from separate threads (`causticskit.h`'s head).

### Views and launch params

| View | From | For |
|---|---|---|
| `optix::Photons<R>` | `PhotonMap::photons<R>()` | `csk::optix::pick`, `gather`; empty for a NONE map |
| `PhotonMapView<R>` | a GPU map's `PhotonMap::view<R>()` | the core's kd walk (`csk::pick`, `csk::gather`) in a kernel or raygen; empty but for a NONE map, uploaded, copied or built on the device |
| `BeamMapView<R>` | a GPU map's `BeamMap::view<R>()` | the host's beam programs, over `handle()`: primitive p is a piece of beam `beam(p)`, which `hit(p, q, h)` tests; or a beam find's pairs, whose beam b `visit(b, q, h)` tests whole, returning the visit's time weight |
| `guide::GuideView`, `FeedbackView` | a GPU device's `Guide::view()`, `feedback()` | `guide::sample`, `aim`; `guide::credit` |
| `PhotonSlots<R>` | `PhotonDeposits<R>::slots()` | `store(i, …)`: slot i is the wave's photon i |
| `BeamSlots<R>` | `BeamDeposits<R>::slots()` | `append(key, …)`: from any thread in any order, the key the beam's place in the store; false past the slots |
| `PairsView` | `GpuPairs::view()` | a find's batch, in `use`'s kernels: pair k is `query(k)` and `deposit(k)`, a beam after a beam find |
| `Records<R>` | `PhotonMap::records<R>()`, `records(PhotonArrays)` | a pair's deposit, `[deposit(k)]` and `host_bits(deposit(k))`, under any accel; or a store's deposit, a query, `[query(k)]` and `host_bits(query(k))`: a kd-order build reorders the map's, so never `[deposit(k)]` |
| `CullMaskView` | a GPU device's `CullMask::view()` | `mark` where lookups will be, `keeps` before a photon is stored (`cull.h`), from any thread of any launch |

- A map's and a guide's pointers stay valid until their next upload, copy, build or clear,
  and a guide's view until its next update or reset too, a beam store's slots until a Compact grows
  them, a find's pairs until its next batch's
  search and the last batch's until a later find passes its checks, a photon store's slots
  and a cull mask's
  bits until the release. The call that replaces or clears them frees or overwrites them
  at once, so launches that read them are queued on the device's stream before it or
  have finished: `cudaFree`, the default free, synchronizes the device (CUDA Programming
  Guide §4.3; its API reference says only that it may), and a host's free is
  stream-ordered (`CSKGpuFreeFunction`).
- `Photons<R>` holds one array of `optix::Photon<R>`, each record and its node. For an
  `RgbPhoton` the bytes a lookup reads (flux, position, radius) lie in two 32 B sectors at
  any alignment, and `report` (`optix_programs.h`) loads them before its radius test. `m[i]`
  (the record), `node(i)` and `host_bits(i)` read photon i. A record for a GPU map is
  aligned to at most 8 B (`gpu.h` asserts it). A NONE map, the kd walk's, holds two arrays
  as a CPU map's, uploaded or built on the device, whose nodes the walk reads 24 B apart.
- Each view is standard layout and trivially copyable (`gpu.h`:132-157 asserts it for all
  but `PhotonMapView`, whose members are plain: `photon.h`:90-100), so params copy it as
  bytes and `offsetof` names its fields for OptiX bound values
  (`OptixModuleCompileOptions::boundValues`). A host may bind a map's count to 0 without
  surface caustics and its times to null in an untimed render: `Photons`' `n` and `times`.
- Declare params that hold a view, as the OptiX Programming Guide (6.6) does:
  `extern "C" __constant__ Params params;`. The views' default member initializers make a
  definition's initialization dynamic, which nvcc and clang refuse for `__constant__`,
  unless every member of `Params` has an initializer.

### Lookups: rays, payload, hit groups

- A lookup traces from `q.x` along +z over [0, `FLT_MIN`] at time 0, with no ray flags;
  `optix::Trace` gives its SBT offset, stride, miss index and mask (by default 0, 1, 0,
  0xFF). Its any-hit ignores every hit, so traversal visits every box that holds `q.x`.
- Payload words, an address taking two, low word first:

| Lookup | Words | |
|---|---|---|
| `pick` (H = `uint32_t`) | 6 | 0 sum, 1 uniform, 2 index, 3 `q.r`, 4 `q.time`, 5 the host word |
| `pick<H>` (other H) | 7 | 0-4 as above; 5-6 the address of the H on the caller's stack |
| `gather` | 2 | 0-1 the address of `{query, &visitor}` on the caller's stack |
| beam sum | 6 | `FixedSum<3>`, two words a channel (`fixed_sum_payload`, `set_fixed_sum_payload`) |

- The hit programs read the words as the caller wrote them: `photon_intersection<H>`
  names pick's H, and `gather_anyhit<V>` the visitor's type. Attribute 0 holds a
  photon's weight; `photon_intersection_seen` adds its weight at its own radius as
  attribute 1.
- Hit group: the map's GAS has one SBT record, so OptiX's SBT index is the instance's
  offset plus `Trace::sbt_offset`. Under `CSK_GPU_ACCEL_IAS` the instance's offset and
  visibility mask are `CSKGpuAccelDesc`'s `sbt_offset` and `visibility_mask` (by default 0
  and 0xFF, within OptiX's limits on the device); under `CSK_GPU_ACCEL_GAS` they are the
  host's instance's. A lookup reaches the map only where its mask and the instance's
  share a bit (`OptixLink.ThroughAnInstancesOffsetAndMask`).
- The structures' build preference (the map desc's `build_quality`, a
  `CSKBuildQuality`): by default HIGH, OptiX's `PREFER_FAST_TRACE`; MEDIUM is no
  preference and LOW `PREFER_FAST_BUILD`, which builds faster with a smaller peak. The
  order OptiX visits primitives in changes with it, so images do too.

### Pipeline requirements

- OptiX 7.0's headers or later for `optix_programs.h`, 7.1's or later for the runtime
  (each release to 9.1 checked). With an OptiX context the device takes the host's
  function table and `OPTIX_ABI_VERSION`, which must be the runtime's
  (`CSK_ERROR_VERSION_MISMATCH`). `GpuDeviceDesc` fills both where OptiX 9's
  `<optix_function_table.h>` is included first, as a host compiler's `<optix.h>` does
  (nvcc's has the device API only); before OptiX 9 the host passes `&g_optixFunctionTable`
  and the version itself.
- Custom primitives (`usesPrimitiveTypeFlags` 0, or with
  `OPTIX_PRIMITIVE_TYPE_FLAGS_CUSTOM`), and `traversableGraphFlags` that allow the
  handle: single-level instancing for an IAS, a single GAS for a bare GAS traced alone.
- The GAS's flags (`CSKGpuAccelDesc::geometry_flags`): by default
  `REQUIRE_SINGLE_ANYHIT_CALL`, without which OptiX may call a primitive's any-hit more
  than once; a host whose intersection programs sum and report nothing may set
  `DISABLE_ANYHIT`, and the library's finds and pick then refuse the map, as they do one
  without `REQUIRE_SINGLE_ANYHIT_CALL`.
- `numPayloadValues` at least the lookup's words, or, with payload types
  (`OptixModuleCompileOptions::payloadTypes`, `numPayloadValues` 0), a type whose
  semantics let the lookup's programs read and write those words; `numAttributeValues`
  at least 1 (attribute 0), or 2 with `photon_intersection_seen`, which OptiX's minimum
  of 2 covers.
- A miss program, which may be empty; `maxTraceDepth` 2 where a closest-hit looks up.
  Direct callables cannot trace, so a host that shades there or in plain kernels walks
  `view<R>()`, credits a find's pairs (`find_pairs`), takes the library's picks (`pick`) or
  drains a lookup queue in a raygen.

### Bits

- OptiX calls any-hit programs in an unspecified order. Sum a gather's visits with
  `FixedSum`. A pick's choice and its scale's bits follow that order (`StreamPick`), its
  distribution does not (`OptixTest.IeeePicksAgreeAcrossLevelsAndFollowTheGather`).
- In the tests, modules built with `-fmad=false` find each query's photons as
  `csk::gather` does, their weights' `FixedSum` the CPU's bitwise, at OptiX's level 0 and
  its default (`OptixLink.IeeeModules`, `OptixTest.DeviceBuildsFindAsTheCpuBuild`), for
  queries whose squared distance to each photon is not within 1e-3 r² of its kernel's r².
- A CPU `Knn` build with a `knn_device` is the build without one bit for bit: the CPU stage and the
  kernel compile one search (`src/knn.h`), neither with a fused multiply-add (the kernel
  under `-fmad=false`, the CPU's under `-ffp-contract=off` or, with MSVC, `/fp:precise` at an
  instruction set without one), and both square roots are IEEE's
  (`GpuPhotonMap.FindsTheCpuBuildsKnnRadii`); a fast-math flag a host gives the library's
  whole build voids that. One exception: a squared coordinate difference that is subnormal
  (two coordinates within 1.1e-19 of each other) is zero in the CPU's build, which flushes
  to zero, and itself on the device, so radii below about 4.4e-16 may differ, and one the
  CPU gives as 0 may be up to 1.9e-19 there.
- A device build's time widths are the CPU build's bit for bit under the same terms, but
  for subnormal times or time differences, which the CPU reads as 0, and for ties in
  distance (`GpuPhotonMap.BuildsTimeWidthsOnTheDevice`): both run `src/knn.h`'s search,
  which settles a tie in time the same whatever the order, but where timed deposits lie
  equally far at the last of the M + 1 a width searches, the two walks may meet them in
  another order (within a leaf, or at coordinates equal along a split's axis) and keep
  different ones.
- Under `--use_fast_math`, measured on driver 615.78.08 with
  OptiX 9.1 (commits c42f0c8, 9c02ed6):
  - fast math implies `-fmad=true`, and OptiX contracts differently at level 0 and at
    its default: the guide's emission (`guide::sample`, `aim`) differs by 1-2 ulps in
    3991 of 4096 photons' floats, and in no choice;
  - OptiX's default level reassociates a product within one basic block, where nvcc's
    PTX keeps the source's order: `HgMedium`'s `flux * (sigma_s * Tr * c)` became
    `((sigma_s * flux) * Tr) * c`, 1-3 ulps off on 24159-24277 of 52411 hits per
    channel. Across a branch's merge the order held, so a host that needs another
    implementation's bits can keep the flux multiply after the hit's branch;
    `csk::HgMedium` multiplies within its block (`records.h`:107);
  - given nvcc's PTX rather than OptiX-IR, OptiX compiled `div.approx(x, sqrt.approx(y))`
    differently with the sqrt in another block (16604 of 52411 hits differ). Give OptiX
    OptiX-IR.

  Fast math permits each of these.
- At OptiX 9.1's default level (driver 615.78.08), `FixedSum`'s sums from OptiX-IR came out
  with the low word 0xffffffff in two other forms of its add: tested before the add, and with
  `detail::round_fixed` returning the conversion alone past 2^24 (`OptixLink.*`,
  `OptixTest.Beams*`; level 0 was right). The form in
  `beam.h` and `math.h` passes. `guide::credit` gives the CPU's sums from OptiX-IR in each form
  (`OptixTest.GuideCreditsAreTheCpus`).
