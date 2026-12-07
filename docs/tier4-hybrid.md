# Tier 4: the hybrid with path tracing

Tier 4 keeps the path tracer's caustic paths and weighs them against the photons by Conty
and Kulla's approximate MIS [CK20 §7.1, eqs. 8-9]. A photon picked at a receiver weighs
W_p, and a light the camera path reaches through casters weighs W_l. W_p + W_l = 1 when both
sides use the same pb and pl, so neither side's caustics are counted twice or lost.

`examples/cskref/hybrid.cpp` and `pt.h` run it on S1, a quad light and a glossy (modified
Phong) caster above a diffuse floor (`s1.h`). PLAN.md 4.3 sketches the same loop for a
production host, in mr-sanders' order.

## What the host adds to tier 1

1. **The photon's pl**, at its first caster vertex, which is the camera path's last vertex
   before the light (`s1.h` `walk_photon`; mr-sanders `photon_kernel.h`:303-340):

   ```cpp
   float light_pdf = light.pdf(p, photon_origin);              // NEE's solid-angle pdf at p
   light_pdf = csk::mis::pl(light_pdf, caster_pdf, caster_delta); // eqs. 8-9: the smaller
   ...
   out.push({x}, {-d, flux, guide_id, light_pdf});             // at the receiver, as tier 1
   ```

   `caster_pdf` is the caster BSDF's pdf of the camera's direction there: from the
   receiver's side toward the light, the photon's path reversed. A delta lobe passes `true`
   and keeps the light's pdf. A delta light's pdf is ∞ (mr-sanders `light_list.h`:743-752):
   pl is then the caster's pdf, or stays ∞ through a delta caster, where W_p = 1.

2. **The pick at a receiver** (a non-delta surface), weighted W_p:

   ```cpp
   csk::Picked const k = csk::pick(view, {x, u, footprint, time}, csk::Kernel::Cone,
                                   csk::FluxLuminance<csk::RgbPhoton>{view, lum});
   if (k) {
       csk::RgbPhoton const& ph = view[k.index];
       float const pb = bsdf.pdf(wo, ph.dir);                  // sampling ph.dir at x
       L += beta * ph.flux * k.scale * bsdf.f(wo, ph.dir) * csk::mis::photon_weight(pb, ph.light_pdf);
   }
   ```

   `footprint` is the pixel's footprint at x (mr-sanders `integrator.cpp`:836): it clips
   each photon's `Knn` radius. `u` is a uniform number for the pick, `time` the camera's
   (or −1).

3. **The chain in the path tracer** (`pt.h` `trace_path`):

   ```cpp
   csk::mis::Chain chain = csk::mis::receiver(pb, has_nondelta, is_delta); // after x's BSDF sample
   ...
   chain = csk::mis::through(chain);                                       // at each caster
   ...
   // a light reached by BSDF sampling, or by NEE from a caster vertex:
   float const w_l = csk::mis::lit(chain, max_caster_bounces)
       ? csk::mis::light_weight(chain.pb, csk::mis::pl(light_pdf, bsdf_pdf, bsdf_delta))
       : 1.0f;
   ```

   `light_pdf` and `bsdf_pdf` are that last vertex's pdfs toward the light, and
   `max_caster_bounces` is the photon walk's limit. W_l multiplies the light's contribution
   on top of the path tracer's own NEE/BSDF weight. A path after the receiver that the
   photons cover but MIS does not weigh is the host's to drop (mr-sanders
   `bounce_kernel.h`:130-137 `suppress_caustic`).

With Pairs emission (tier 3), the pick's contribution also credits `ph.guide`. In a medium,
a scatter's chain is `csk::mis::scatter(phase_pdf)`, against beams only: no source weighs
volume points (PLAN.md 3.1).

## Checks every new host runs first

Both need no reference renderer (PLAN.md 4.5):

- **C3** (`cskref c3`): the hybrid equals path tracing on a glossy caster's caustic under an
  area light. A missing or one-sided weight, or a pb or pl from the wrong vertex, shows as
  a bias.
- **C2** (`cskref c2`): an IOR-1 sphere between the light and the receiver must change
  nothing. NEE's shadow rays are blocked by the sphere, the paths through it carry W_l and
  the photons W_p, so only W_l + W_p = 1 gives the unoccluded image.

Both print the photons' share of the hybrid's caustic, which must lie in [0.2, 0.8]:
otherwise one side carries everything and the check degenerates to "photons = PT". The
statistics are Welch's t over 32 seeds, Bonferroni over regions, calibrated by an A/A run
(`aa`; `docs/validation-0.4.md`).
