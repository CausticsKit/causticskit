# Caustics in a path tracer

The usual integration: the path tracer keeps everything but its caustics, which come from a
photon map, Jensen's caustic map [Jen96]. Nothing may be counted twice or lost.

1. **Photons.** Trace them from the lights as `examples/tier2.cpp` does, and store one only at
   a diffuse surface reached after at least one specular bounce (L S+ D); its walk ends there.
2. **Camera paths.** At a diffuse vertex, add the gather (the BSDF without its cosine, times
   each photon's flux and weight). From that vertex on, emission reached through specular
   bounces alone (D S+ L) is not counted: the photons carry it. Next-event estimation, which
   never samples through a specular surface, and emission seen from the camera through
   specular bounces (E S* L) are unchanged.
3. **Which diffuse vertices.** Gathering at every one replaces every D S+ L path. Gathering at
   the first only is cheaper: drop D S+ L there alone, and later vertices count it as before.
4. **Path length.** A path tracer that caps its vertices must cap the photons' paths the same
   way, or photons add paths it never had: store a photon's bounce count in
   `Deposit::host_bits`, and let `gather`'s `accept` reject `view.host_bits(i)` past what the
   camera path has left. Under Russian roulette alone there is nothing to do.
5. **Radius.** One pass: `Radius::knn()` needs no length. Progressive, a photon pass each
   sample: `Radius::global(r0, 2.0f / 3.0f, k)` [KZ11]. r0 is the scene's, as pbrt-v4's SPPM
   leaves it to its `radius` parameter: a larger one is smoother and blurrier at first, a
   smaller one sharper and noisier, and either converges as the radius shrinks. A pass's
   `Radius::knn()` radii show the scale at which photons meet.

The check: the image's mean equals plain path tracing's within noise, the caustics' regions
included.
