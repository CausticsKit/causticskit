# Interactive and animated rendering

A viewport restarts when its camera, lights or geometry change, and an animation renders one
frame after another. The library keeps no frame state: the photon map is rebuilt every pass,
and only the guide improves over time [CK20 §3]. What carries over is the host's statistics,
the guide and the objects themselves.

1. **Restarting.** The progression is the host's. `Radius::global(r0, alpha, pass)` counts
   passes from 0 [KZ11 eq. 15], so a restart passes 0 again. SPPM's per-pixel r, n and τ
   (`csk::radius::PixelState` or the host's fields, [sppm.md](sppm.md)) and the pass count
   are statistics of the pixel's region of the scene [HJ09 §3.2]: after any change, reset
   them to r0, 0 and 0.
2. **Stores and maps.** A build takes its store's deposits, leaving the store empty, and
   empties the map first, so one store and one map serve every pass and frame. Stores keep
   their capacity; `clear()` frees a map's memory. An upload, copy or download of an
   unchanged map makes no CUDA call.
3. **Keeping the guide.** Each update mixes the priors with the credits so far, the priors
   weighing 1/(k + 1) at update k [CK20 §5]. A kept pair keeps every cell's density positive
   and the flux is divided by it, so a stale table costs variance where a caustic moved, not
   the mean (derived). It is biased by a caster that left its pair's sphere, a light that now
   reaches a left-out pair's caster, or a light or caster added since the build, whose
   caustics vanish for want of a pair ([tier3-guided.md](tier3-guided.md), step 1): all need a
   new `guide.build`.
4. **Resetting the guide.** `guide.reset()` returns the table to the priors; the host restarts
   its own k at 1 for `update(k)`. On a GPU, a Pairs guide's `reset()` fails with
   `CSK_ERROR_INVALID_OPERATION` unless the guide holds its visibility (GPU-built, or uploaded
   with `CSK_GPU_GUIDE_VISIBILITY`). For a CPU guide copied to a GPU: `reset()` the CPU guide,
   `discard()` the GPU guide's pending credits, and `upload` again. Open PGL resets its field
   "when the lighting or the scene geometry changed" (its changelog, 0.3.1); for a camera
   move, a reset is the host's choice (unsourced).
5. **The cull mask** holds the points known before the photons [Kern23 §3.7]: clear and mark
   it every pass, and trace the photons again after a camera move, as a map built under the
   old mask lacks photons new points need. An r0 above the mask's radius is faster with a new
   `csk::CullMask`; `CullMaskView::mark` covers the wider ball correctly, but more slowly.
6. **Motion blur and animation.** Within a frame, timed deposits and lookups weigh by time
   ([tier5-extras.md](tier5-extras.md), Motion blur). Across frames, each frame traces and
   builds its own maps; only the guide carries over.

The check: after a change, the image converges to a fresh render of the new scene; a kept
guide changes only its noise.
