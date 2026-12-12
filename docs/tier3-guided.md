# Tier 3: guided emission

Tier 3 replaces `Power` emission with Conty and Kulla's photon guiding [CK20 §4-5]. Each
(light, caster) pair has a table of cells over the cone from the light to the caster's
bounding sphere. Photons leave through those cones, and the lookups credit the cells whose
photons were seen, so later passes emit more where caustics are visible.

`examples/tier3.cpp` runs it on S0, and `cskref c1 pairs` (`tests/cskref`) gates C1's
convergence under it. S0 has one light inside the mirror's bounding sphere and one caster,
so it never needs three things a real scene does: priors, the first-hit test, and aim's
cone. This page covers them.

## What the host adds to tier 2

1. **Pairs and priors**, once per scene:

   ```cpp
   std::vector<CSKEmitter> emitters = {{light_id, /*infinite*/ 0}, ...};
   std::vector<CSKCaster> casters = {{caster_id, {cx, cy, cz}, radius}, ...};
   std::vector<float> priors(emitters.size() * casters.size());  // emitter-major
   for (e, c)
       priors[e * casters.size() + c] = csk::guide::ck20_prior(
           csk::guide::sphere_solid_angle(camera_pos, center[c], radius[c]), p_avg[e][c], w[e][c]);
   csk::Guide guide(dev);
   if (!guide.build(csk::GuideDesc::pairs(emitters.data(), n_e, casters.data(), n_c, priors.data())))
       guide.build(csk::GuideDesc::power(emitters.data(), n_e, powers));  // e.g. over budget
   ```

   - A caster's sphere must hold the whole caster. Directions to any part outside it are
     never emitted by that pair, which biases the image.
   - `ck20_prior(Ω, p, w)` is CK20 eq. 2, Ω·S(p)·w with S = 1 / (1 + 1/p²) (eq. 1).
     Ω is the caster's solid angle seen from the camera (`sphere_solid_angle` gives 2π, a
     hemisphere, from inside the sphere). p is the light's average NEE pdf, in solid angle,
     from the caster's centre, and w the mean of radiance / pdf over those samples [CK20 §4.2].
   - The priors, normalised, are the first pass's table, and keep a share 1/(k + 1) of
     pass k's, the rest learned [CK20 eq. 7]. A pair with prior 0 is left out.

2. **Emission**: per photon, sample, aim, scale, and keep the cell.

   ```cpp
   csk::guide::Sample const l = csk::guide::sample(g, i, u_point, u_dir);
   if (!l) continue;
   csk::guide::Aim const a = l.infinite
       ? csk::guide::aim_infinite(g, l, host.light_dir(l.light, l.u_point), scene_center, scene_radius)
       : csk::guide::aim(g, l, host.light_point(l.light, l.u_point));   // offset a.origin off the emitter
   Rgb const flux = host.intensity(l.light) * a.power_scale / n;    // power, for an infinite light
   host.walk_photon(a.origin, a.dir, flux, /*record.guide*/ l.id, /*first hit*/ l.target, out);
   ```

   - **No casters.** `guide.build(csk::GuideDesc::caster_free(weights, n_lights))` makes a pair
     a light, `weights[e]` light e's prior (its power gives Power's first pass), `l.light` its
     index and `l.infinite` false. Skip `aim` and `aim_infinite`: emit as Power does, your own
     `SampleLe` taking `l.u_point` and `l.u_dir`, and divide by `l.density` in place of Power's
     pmf. Each tile is then a histogram over the light's own sampling [FG+ 4.1]. `sample` warps
     `u_dir` alone, so pass `l.u_dir` to the input that sets the light's direction, which can
     differ by light type (pbrt-v4's `SampleLe`, lights.cpp, takes it from `u2` for an area light
     and from `u1` for a point or spot light); else the guide steers the wrong input.
   - **Aim's cone.** From outside the caster's sphere, `aim` maps the cell's sample into
     the cone the sphere subtends, preserving solid angle; from inside the sphere, into
     the whole sphere of directions (S0's case). `power_scale` is that solid angle over the
     table's density, so `flux` is already divided by the photon's pdf.
   - **The first-hit test.** Pairs' cones overlap, so CK20 rejects rather than accounts for
     the overlap (§4.1, Fig. 5). The walk traces the photon's first ray, and if the first
     surface hit is not caster `l.target` (your id from `CSKCaster::id`), the photon stores
     nothing and ends; `l.target` kNone, the only caster, takes any hit. Each light path is
     then counted by its own pair only. S0's walk
     drops those photons without a test, because it stores only after a mirror bounce; a
     scene with several casters needs the test.
   - `l.id` goes into the record (`csk::RgbPhoton::guide`, or your own field) so that a
     lookup can credit it.
   - Optionally, `csk::Radius::deposited()` with each photon's footprint is CK20's own
     radius [CK20 eq. 5]. `Aim`'s cone is one photon's, so with n photons a pass the
     footprint is `(a.cone_radius + a.cone_spread · distance) / sqrt(n)`, a disk of 1/n of
     the cone's area [CK20 §4.3]. For beams, n is the n_photons · p_beam photons that keep
     them (derived): eq. 5's density counts the photons that represent the cone, and CK20's
     beams, sized "similarly to surface photons" (§6.2), are the case p_beam = 1.

3. **Credits** at every lookup, from any thread: the luminance a photon adds, to its cell.

   ```cpp
   csk::guide::FeedbackView const fb = guide.feedback();   // once a pass
   csk::guide::credit(fb, csk::guide::Channel::Surface, rec.guide, lum(contribution));
   ```

   CK20 credits every photon whose own radius holds the lookup, the pick keeping the clipped
   radius (§4.3; §6.1: "we only use the large radius for accumulating the visibility signal
   and clip the rendering radius to the pixel footprint"). `csk::pick`'s `seen` does so in
   place of the credit above, with kernel × weight × time kernel at each photon's own radius
   (`weight` = `FluxLuminance`: eq. 6's credit); on the GPU, `GpuPickDesc::credit` at 1 a
   query, `energy` the weight (`map.pick(queries, desc, &guide)`), or
   `csk::optix::photon_intersection_seen` and `photon_anyhit(seen)`, whose `seen` takes
   (i, w, host). A per-query map's photons have no radius of their own, so there `seen` is
   never called and `credit` is refused: credit the picked photon, or a gather's pairs. On nine
   scenes, the picked photon's credit alone tested better on the image (1.037x the GPU
   efficiency) and tied on the caustic (1.011x [0.997, 1.024]), and `seen` adds 10-23% CPU
   time. A gather's visitor or a kernel over a find's pairs credits each pair,
   an atomic add each; the picked photon's credit alone takes one a query.

   ```cpp
   csk::Picked const k = csk::pick(view, q, kernel, weight, csk::AcceptAll{},
                                   [&](uint32_t i, float w) {
       csk::guide::credit(fb, csk::guide::Channel::Surface, view[i].guide, w);
   });
   ```

   Beams credit `Channel::Beam`; volume points credit `Channel::Surface`. Credits are summed
   in fixed point, rounded to the nearest 2⁻³² and clamped below 2³², so one of at most 2⁻³³
   is lost, and a cell's sum over a pass saturates at 2³²: where they are that small or that
   large, scale them all by one constant, which the fold's normalisation cancels [CK20 §5].

4. **Learning**, between passes: `guide.update(k)` before photon pass k ≥ 1 folds the
   credits in [CK20 eq. 7]. `guide.view()` and `guide.feedback()` are then valid until the
   next update.

## Checks

- `examples/tier3.cpp` must store over twice as many photons in its last pass as in its first:
  about a quarter of the first pass's photons reach the mirror.
- `cskref c1 pairs` passes C1's gate under guided emission: guiding changes the emission
  pdf only, so the exact irradiance still holds. A wrong flux scale fails it.
- The library's own tests check `aim` against the cone (`Guide.AimFollowsTheConeAndKeepsThePower`)
  and the sphere's solid angle (`Guide.SphereSolidAngleFromInsideIsAHemisphere`).
