# Caustics in a path tracer

The usual integration: the path tracer keeps everything but its caustics, which come from a
photon map, Jensen's caustic map [Jen96; Jen01c 2.4.3]. Nothing may be counted twice or lost.
S below is a scatter by a delta lobe (mirror, glass) and D one by any other; at a surface
with both (a coat), the lobe sampled there decides. Glossy casters, which next-event
estimation reaches too, are tier 4's ([tier4-hybrid.md](tier4-hybrid.md)).

1. **Photons.** Trace them from the lights as `examples/tier2.cpp` does. A photon that has
   scattered by S alone (L S+) is stored wherever the surface has a non-delta lobe, and walks
   on only by S.
2. **Camera paths.** Where the surface has a non-delta lobe, add the gather with its non-delta
   lobes' BSDF (without its cosine), times each photon's flux and weight. After a D scatter,
   emission reached through S alone (D S+ L) is not counted: the photons carry it.
   Next-event estimation, which samples no delta lobe, and emission reached through S alone
   from the camera (E S* L) are unchanged.
3. **Which vertices.** Gathering at each replaces every D S+ L path, as Jensen never path
   traces caustics [Jen01c 2.4.3]. Gathering at the first only, where his accurate evaluation
   takes them from the caustic map [Jen01c 2.4], takes fewer lookups: the rule above then
   applies to that vertex's D scatter alone, and deeper D S+ L paths are path traced.
4. **Path length.** A path tracer that caps its vertices must cap the photons' paths the same
   way, as Mitsuba 0.6's photon mapper does (photonmap.cpp:98, photonmapper.cpp:450): store a
   photon's bounce count in `Deposit::host_bits`, and let `gather`'s `accept` reject
   `view.host_bits(i)` past what the camera path has left. The
   photons' own cap must be no lower than the most a camera path has left, or long S chains
   are lost. Under Russian roulette alone there is nothing to do.
5. **Radius.** One pass: `Radius::knn()` needs no length. Progressive, a photon pass each
   sample: `Radius::global(r0, 2.0f / 3.0f, k)` [KZ11]. r0 is the scene's, as pbrt-v4's SPPM
   leaves it to its `radius` parameter: a larger one is smoother and blurrier at first, a
   smaller one sharper and noisier, and either converges as the radius shrinks.

The check: the image's mean equals plain path tracing's within noise, the caustics' regions
included.
