# Unified points, beams and paths

This guide shows how to build unified points, beams and paths (UPBP) on CausticsKit. It is for
readers who know the method from its paper, and for readers who are about to implement it. Read
[Vertex connection and merging](vcm.md) and [Volumes](volumes.md) first, because UPBP joins the
two.

## The method in plain words

To render light in a medium with photons, you would pick one way to store it and one way to
look it up. [Volumes](volumes.md) describes two such choices, volume photons and photon beams.
Each choice falls short somewhere. Volume photons handle dense media better, and photon beams
handle thin media better [KGH14 §5.2]. Paths without any photons render some light better than
both. A scene with several kinds of media is rendered well by no single choice [KGH14 §9].

UPBP, by Křivánek and co-authors [KGH14], uses all of them. It is vertex connection and merging
(VCM) with media. A light subpath stores its vertices on surfaces as in VCM. It stores its
vertices inside media as volume photons, which the literature also calls photon points, and its
segments inside media as photon beams. A camera subpath connects and merges on surfaces as in
VCM. Inside media, it also looks up the volume photons and the photon beams, at its vertices and
along its segments. Each of these lookups is an *estimator*, and multiple importance sampling
(MIS) weighs all of them against the connections.

The library stores the vertices and the beams, builds the maps, and finds what each camera
vertex or segment merges with. Both subpaths, the connections, the transmittance, the phase
functions and every MIS weight remain yours.

## The estimators and their names

Křivánek and co-authors name an estimator by the stored data, then the query, then the
dimension of the blur [KGH14 §4.2]. P stands for a point and B for a beam. P-B2D therefore
gathers volume photons along a query beam, which is a camera segment. Jarosz and co-authors,
who introduced the volumetric estimators in 2011 [Jar11], put the query first. The two orders
give the same letters to different estimators. This page uses the names of KGH14, as Moonen and
Jalba do in their GPU renderer of 2023 [MJ23].

| KGH14 | Query first | Stored | Query | Blur | Library call |
|---|---|---|---|---|---|
| P-P2D | P-P2D | Surface vertices | Surface vertex | Disc | `csk::gather`, as in VCM |
| P-P3D | P-P3D | Volume photons | Medium vertex | Ball | `csk::gather`, weight × 3 / (4r) |
| P-B2D | B-P2D | Volume photons | Medium segment | Disc | `csk::gather_ray` |
| B-P2D | P-B2D | Photon beams | Medium vertex | Disc | `BeamMap::gather` with a `csk::Query` |
| B-B1D | B-B1D | Photon beams | Medium segment | Interval | `BeamMap::gather` with a `csk::beam::Query` |

The query is a vertex or a segment of the camera subpath. KGH14's renderer evaluates all of
these estimators except B-P2D, which it leaves out for efficiency [KGH14 §8]. The library has
every row, so the choice is yours.

## Step 1: store the vertices and the beams

```cpp
csk::PhotonDeposits<LightVertex> surface(dev), medium(dev);
csk::BeamDeposits<LightBeam> beams(dev);

// In the light tracer: a vertex y on a surface or in a medium, and a segment in a medium.
surface_block.push({y}, vertex);
medium_block.push({y}, vertex);

csk::beam::Header h;
h.p0 = a;
h.p1 = end;
h.radius = std::max(r_bb1d, r_bp2d); // the larger radius of the two beam estimators
beam_block.push(h, beam);
```

`LightVertex` and `LightBeam` are your records. They hold the subpath's throughput, the
arriving direction, a beam's medium and the quantities of your MIS weights. The lookups never
read a record, so `csk::HgMedium` plays no part. A volume photon's throughput contains the
transmittance to its vertex divided by the pdf of the collision there, which is the deposit
density of the Volumes guide [KGH14 eqs. 9 and 11]. A beam's throughput has no such factor
[KGH14 eqs. 13 and 17].

- **The flux** of a record is the throughput divided by the number of light subpaths that feed
  its estimator. The numbers can differ. KGH14 stores fewer beams than points [KGH14 §8].
- **Short photon beams.** KGH14 ends each photon beam at the light subpath's next collision,
  and runs each camera segment to the next surface [KGH14 §8]. Set `h.p1` accordingly. The
  estimator of such a short beam has no transmittance along the beam [KGH14 eq. 55].

## Step 2: build the maps with a radius per estimator

Each estimator has a radius of its own. KGH14 keeps the radii fixed for the whole render
[KGH14 §10], and GPUUPBP can shrink each from pass to pass, at a rate set by the dimension of
its blur [MJ23, `renderer/renderer.cpp`]. One map still serves two estimators. Build it at the
larger of their two radii, as step 1 does for the beams, and let each lookup clip the radius to
its own.

```cpp
csk::PhotonMap surface_map(dev), medium_map(dev);
csk::BeamMap beam_map(dev);

if (!surface_map.build(surface, csk::Radius::global(r_surf, 1.0f, 0)) ||
    !medium_map.build(medium, csk::Radius::global(std::max(r_pp3d, r_pb2d), 1.0f, 0)) ||
    !beam_map.build(beams)) // no radius: each beam brings its own
    return report(dev);     // your error handling
```

Called with 1 and 0 as its last two arguments, `Radius::global` stores exactly the radius you
pass. For a schedule, `csk::radius::global(r0, alpha, pass, dims)` returns the radius of a pass
for a blur of `dims` dimensions [KZ11 eq. 20, PPB11 §4]. `dims` is 3 for P-P3D, 2 for the
discs and 1 for B-B1D.

## Step 3: evaluate the estimators

A camera vertex on a surface evaluates P-P2D over `surface_map`, which is the merge of the VCM
guide. A camera vertex at `x` inside a medium evaluates P-P3D and B-P2D. A camera segment
inside a medium, from `o` in the direction `d` between the distances `t0` and `t1`, evaluates
P-B2D and B-B1D. The functions `pp3d`, `pb2d`, `bp2d` and `bb1d` are yours, and `z` is your
camera vertex or segment.

```cpp
auto const points = medium_map.view<LightVertex>();
auto const segments = beam_map.view<LightBeam>();

// P-P3D
csk::gather(points, csk::Query{x, 0.0f, r_pp3d}, csk::Kernel::Uniform, [&](uint32_t j, float w) {
    L = L + pp3d(z, points[j]) * (w * 3.0f / (4.0f * r_pp3d));
});
// P-B2D
csk::gather_ray(points, csk::RayQuery{o, d, t0, t1, r_pb2d}, csk::Kernel::Uniform,
                [&](uint32_t j, float t, float w) { L = L + pb2d(z, points[j], t) * w; });
// B-P2D
beam_map.gather(csk::Query{x, 0.0f, r_bp2d}, [&](uint32_t i, csk::beam::PointHit const& h, float) {
    L = L + bp2d(z, segments[i], h) * h.k;
});
// B-B1D. The members are origin, dir, t_near, t_far, u_width and w_pixel.
csk::beam::Query const q{o, d, t0, t1, 0.0f, r_bb1d};
beam_map.gather(q, [&](uint32_t i, csk::beam::Hit const& h, float) {
    L = L + bb1d(z, segments[i], h) * (h.k / h.sin_theta);
});
```

Each lookup gives the kernel of its estimator. Your function supplies the rest, which is the
two throughputs, the scattering coefficient times the phase function (the ρ of KGH14
[KGH14 §4.2]), the transmittance and the MIS weight [KGH14 eqs. 9, 11, 13 and 17].

- **P-P3D.** The library's kernels divide by the area of a disc. The factor 3 / (4r) turns the
  weight of `Kernel::Uniform` into a division by the volume of the ball.
- **P-B2D.** `t` is the photon's place along the camera ray, for the transmittance.
- **B-P2D.** `h.k` is 1 / (π r²), and `h.s` is the length along the beam from `p0`.
- **B-B1D.** `h.k` is 1 / (2 × width). With `u_width` at 0, a `cone_slope` of 0 and no
  `pixel_footprint` on the map, the width is the smaller of `w_pixel` and the beam's radius.
  `h.s` is the length along the beam, `h.tc` is the place along the camera ray, and
  `h.sin_theta` is the sine of the angle between the two.
- **The last argument** of a beam visit is a time weight, which is 1 without motion blur.

## The weights are yours

The library's `csk::mis` functions are not UPBP's weights. Moonen and Jalba give a recursive
form of them with three quantities for each vertex, d^shared, d^BPT and d^PDE [MJ23 §4.3]. Store
them in each record, as you store VCM's quantities. Give P-P3D, P-B2D and B-B1D a pdf of zero
unless both merged vertices are in a medium. Give P-P2D a pdf of zero when either vertex is in a
medium or on a specular surface [MJ23 §4.4]. Their form leaves out B-P2D and assumes long beams.
For B-P2D and for short beams, take the pdfs from KGH14 [KGH14 eq. 47, §7.3]. Their renderer,
[GPUUPBP](https://github.com/nolmoonen/gpuupbp), is a complete UPBP on one GPU to compare
against.

## On a GPU

Each lookup has a batched form. `PhotonMap::find_pairs` takes camera vertices or camera
segments, and `BeamMap::find_pairs` takes camera vertices or the segments of a
`csk::beam::Query`. Your kernel then weighs each pair. [GPU rendering](gpu.md) describes the
calls, and the [GPU reference](../reference/gpu.md) lists the function that weighs a pair of
each kind.

## Check your work

Compare each estimator alone, UPBP and bidirectional path tracing on the light that all of
them can sample [KGH14 §9]. Such a path scatters in a medium and then reaches the camera
through specular surfaces only. To keep only these paths, a camera subpath ignores every
contribution on a non-specular surface until its first vertex in a medium. All the images must
agree within noise. The check of the [VCM guide](vcm.md) applies as well.

## Details

The [API reference](../reference/api.md) has every signature. The bracketed keys are listed in
[References](../reference/references.md).

- **Beams need Embree.** The library must be built with `CAUSTICSKIT_ENABLE_BEAMS`.
  `dev.supports("beams")` returns whether this build has them.
- **Camera segments.** A `csk::RayQuery` covers `t0` ≤ t < `t1`, so consecutive segments
  count each volume photon once. A `csk::beam::Query` covers `t_near` ≤ t ≤ `t_far`. Do not
  compile code that calls `csk::gather_ray` with fast math
  ([Conventions](../reference/conventions.md#volume-photons)).
- **Clipping only shrinks.** `Query::r`, `RayQuery::r0` and `beam::Query::w_pixel` never widen
  a stored radius, and a value of 0 keeps it. The map must therefore hold the larger radius.
- **Other kernels.** An estimator may use any normalised kernel [KGH14 §4.2]. Pass another
  `csk::Kernel` to `gather` and `gather_ray`. For B-P2D, `csk::kernel(K, 1.0f, h.d2, h.r)`
  returns the kernel `K` in place of `h.k`.
