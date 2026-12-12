# Per-query radii

A query's `Query::r` > 0 clips each photon's kernel radius (`csk::kernel_radius`). Against a
`Radius::per_query()` map, whose photons' radii are +inf, r is the kernel's radius and must be
finite and > 0 ([conventions.md](conventions.md), Kernel weights): at any other r the kernel
radius stays +inf, so a lookup finds nothing, and the kd walk (`csk::gather`, `csk::pick`, a GPU
find or pick under NONE) tests every photon first. A photon counts where d² < r², strictly
(pbrt tests d² ≤ r²; a photon exactly at r has probability 0). The library takes r as a number:
it traces no differentials or cones and knows no camera.

1. **SPPM's per-point radius.** Each pixel's radius shrinks after every pass by its photon
   counts [HJ09 §3.2]. The host keeps it, in `csk::radius::PixelState` or its own fields,
   updates it with `csk::radius::sppm_update` ([sppm.md](sppm.md)), and passes it as the
   query's r against a `Radius::per_query()` map (on a GPU, `GpuQueries::r`). The initial
   radius may differ between pixels: make the `csk::CullMask` with the largest.
2. **An initial radius from the pixel.** PPM starts each hit point at "a non-zero value such
   as the footprint of the pixel" [HOJ08 §4]; CK20 clips its rendering radius to the pixel
   footprint, from the query ray's differentials [CK20 §6.1-6.2]. A kernel clipped to a fixed
   footprint shrinks only as the photons' radii do.
3. **Ray differentials** give a hit's footprint as a parallelogram [Ige99 §4]. The library's
   kernel is a disc, so the host reduces it to one r. Differentials follow specular chains
   only; rough lobes need path differentials [AM21 §4].
4. **Ray cones** carry one width along a path, widened at each hit by the surface's curvature
   [AM19 §20.3.4] and by a rough lobe's spread [AM21 §4]. A cone is isotropic, as the kernel
   is. pbrt-v4's wavefront keeps no differentials past the camera, so the CausticsKit pbrt-v4
   fork keeps a cone a pixel, widened by each sample's pdf as NVIDIA's RTX Path Tracing SDK
   does, and picks with the larger of the cone's radius and the mean length of the two vectors
   of `Camera::Approximate_dp_dxy` (`src/pbrt/wavefront/hybrid.h`, `HybridCone`).
5. **Along a camera ray.** `csk::RayQuery{o, d, t0, t1, r0, dr}` clips each volume photon to
   r0 + dr t, a cone from the ray's differential when dr > 0, which then needs r0 > 0 [Šik25
   §4.1]. A beam query takes one pixel width, `beam::Query::w_pixel`; where it is ≤ 0, the
   map's `BeamMapDesc::pixel_footprint` gives the eye's angle a pixel times the distance.
6. **Photon-side radii**, `Radius::deposited()`: CK20's footprint from the guide's cone
   ([tier3-guided.md](tier3-guided.md), step 2), or photon differentials, Igehy's traced from
   the light, whose kernel is anisotropic [Sch07 §5.3]. The library's kernels are discs: the
   host deposits a radius whose disc holds that kernel and weighs by it in its visitor.

The check: with radii that shrink, the image converges to path tracing's ([sppm.md](sppm.md),
Checks).
