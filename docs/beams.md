# Beams in a path tracer

[path-tracer.md](path-tracer.md) for media: photon beams carry the volume caustics, the light
that reaches a medium through casters, and the path tracer keeps the rest. The calls are tier
5's ([tier5-extras.md](tier5-extras.md), Beams). The pbrt-v4 fork's CK20 hybrid does it in
homogeneous media, with tier 4's MIS, on the GPU, and gates it against `volpath` and `bdpt`
(its CAUSTICSKIT.md, section 9, Media in the hybrid).

1. **Which photon segments.** Past a caster (L S+, or L C+ with tier 4's casters), each
   straight segment of a photon's walk through a scattering medium is a beam [Jar11 §8, CK20
   §6.2], its flux the photon's where it enters. It ends where the ray does:
   - at a surface, a long beam, whatever the tracking draws before it: its flux falls by the
     transmittance along it, analytic in a homogeneous medium [Jar11 §5.2, eq. 38];
   - where the ray leaves the scene, a short beam to the walk's first collision: the
     tracking's survival cancels the transmittance in the channel it samples [Nov18 §5.2.2],
     so with `csk::HgMedium` its `RgbBeam::sigma_t` is σ_t − σ_t,0 (0 in a grey medium).

   The walk ends at its first collision (CK20 §7.2's rule, in media): a later beam or photon
   would count again light that the camera's segments through the collision gather. Light
   that scatters in a medium before its first caster is the path tracer's alone.
2. **The width.** A beam is `radius` wide where it starts, the photon's footprint [CK20 eq. 5],
   and widens by `cone_slope` along it. A progressive radius is
   `csk::radius::global(r0, alpha, pass, 1)` [PPB11 eqs. 16-17].
3. **Camera segments.** Each camera segment through a scattering medium, to the next surface,
   is a `beam::Query` over [0, t_far] and adds every beam it crosses, Beam × Beam 1D [Jar11
   §7.3, eq. 38]: β · σ_s(x) · T_c · f_p(ω_o, ω_i) · Φ · T_b(s) · k / sin θ, β the camera
   path's throughput at the segment's start, x the closest point on it, s along the beam, T_c
   and T_b the two legs' transmittance. t_far is the surface's t, or the smaller
   `csk::beam::cull_distance(σ_cull, u)`, which divides T_c by the cull's survival
   e^(−σ_cull d_cam) [CK20 §6.2.2]. `u_width` draws one width between the pixel's
   (`w_pixel` or the map's `pixel_footprint`) and each beam's [CK20 §6.2.1].
4. **What the path tracer keeps** (CK20 is silent on beams' MIS; UPBP's weights [KGH14]
   weigh beams against paths from each subpath's pdfs, GPUUPBP [MJ23]
   kernel/pde/functs_bb1d.cuh:215-246; not compared here). Without MIS, a camera path that
   scattered in the medium drops the light it reaches through casters alone (M S+ L), as
   path-tracer.md's D vertex does. With tier 4, a camera scatter starts its chain,
   `csk::mis::scatter(phase_pdf)`, and each beam weighs W_p =
   `csk::mis::photon_weight(pdf, light_pdf)`: pdf is f_p's of −h.dir, toward the beam's start,
   and `light_pdf` the photon's pl (`RgbBeam::light_pdf`, tier 4's step 1). The light the path
   reaches weighs W_l, as on surfaces.
5. **Path length.** A capped path tracer caps beams as path-tracer.md's point 4 caps photons:
   `gather` has no `accept`, so the functor reads `view.headers[i].host_bits` and adds nothing
   past what the camera path has left.
6. **Heterogeneous media** (untested: the fork refuses them). `csk::RgbBeam` and
   `csk::HgMedium` are the only homogeneous parts; the host's own record and functor replace
   them, taking σ_s(x) and T_c from its medium (ratio tracking along the camera leg [Nov18
   §5.3.1]). A short beam to the walk's first real collision needs no T_b in the channel the
   tracking samples [Nov18 §5.2.2], but each other channel's Tr_c / Tr_0 along it, which has
   no closed form (spectral tracking [Nov18 §6.5.2]); a long one needs an unbiased T_b too
   [PPB11 §5.2]. Ending every beam at the first real collision or the surface, whichever
   comes first, with T_b = 1, needs none in a grey medium (derived).

The check: the image's mean equals plain path tracing's within noise, the volume caustic's
regions included.
