# UPBP on the library

Unified points, beams and paths [KGH14] adds photon points and beams in media to
[VCM](vcm.md). The library stores the points and beams and finds what each camera vertex or
segment merges with; subpaths, connections, transmittance and every weight stay the host's.

1. **Names.** KGH14 and MJ23 put the photon data first, Jarosz et al. 2011 the query
   [KGH14 4.2]. Below, KGH14's name comes first, Jar11's order in brackets.
2. **Estimators.**
   - P-P2D (same), on surfaces: `csk::gather` over a map of surface vertices, as in vcm.md.
   - P-P3D (same): `csk::gather` over a map of medium vertices. The library's kernels are
     normalised in 2D (conventions.md), so the host scales `Kernel::Uniform`'s w by 3 / (4 r).
   - P-B2D (B-P2D): `csk::gather_ray` along a camera segment, over the same map. On the GPU it
     runs only inline, being `CSK_HD`, over a NONE map's `view<R>()`.
   - B-P2D (P-B2D): no call. KGH14 leaves it out [KGH14 8]; GPUUPBP traces a short ray at the
     camera point against its instanced beam cylinders (kernel/pde/program_bp2d.cu).
   - B-B1D (same): `csk::BeamMap::gather` per camera segment ([beams.md](beams.md)); on the
     GPU, `BeamMap::find_pairs` or the host's OptiX programs over `BeamMapView::hit`.
3. **Records** carry the throughput, the arriving direction, a beam's medium and sampling pdfs,
   and MJ23's d^shared, d^BPT and d^PDE [MJ23 4.3], as GPUUPBP's `LightVertex` and `LightBeam`
   do (shared/light_vertex.h). Each visit weighs its estimate from them; a volumetric estimator
   needs both vertices in a medium [MJ23 4.4].
4. **Beams.** KGH14 uses short photon beams and long query beams [KGH14 8]: a short beam ends
   at the walk's next collision (beams.md, point 1), and a `beam::Query` runs to the surface.
5. **Radii and kernels.** GPUUPBP shrinks one radius per estimator each iteration
   (renderer/renderer.cpp). For points, `Radius::global(r_i, 1.0f, 0)` gives any schedule;
   clipping by `Query::r` and `RayQuery::r0` (or `Radius::per_query()`) gives P-P3D and P-B2D
   their own radii over one map. A beam's `beam::Header::radius` is the host's; with
   `cone_slope` 0, `u_width` 1 and no `BeamMapDesc::pixel_footprint`, CK20's randomised width
   and pixel floor [CK20 6.2.1] drop out and `beam::hit`'s k = 1 / (2 r) is constant. K_d may
   be any normalised kernel [KGH14 4.2], so these replace GPUUPBP's Epanechnikov ones.
6. **A reference host.** GPUUPBP [MJ23] runs UPBP on one GPU, every merge on RT cores
   (kernel/trace_camera.cu, kernel/pde/).

The check: medium transport, L(S|D|M)* M S* E, by each estimator, UPBP and BPT [KGH14 9].
