# Interactive rendering

This guide is for a renderer whose image restarts when the camera, a light or the geometry
changes, as a viewport's does. It also covers the frames of an animation. It says what to reset
after a change and what to keep. Read the [tutorial](../tutorials/path-tracer.md) first. The
sections on the guide and the cull mask build on [Guided emission](guiding.md) and
[Stochastic progressive photon mapping](sppm.md).

## The idea: the library keeps no image state

The approach you would try first after a change destroys every library object and makes it
again. That is correct. It also returns and reallocates memory at every change, and it throws
away what the guide has learned.

The library does not need it, because nothing in a photon map lasts longer than one pass. Each
build first empties the map and takes the photons out of the store. One store and one map
therefore serve every pass of every frame. The store keeps its capacity, and a CPU map keeps
its memory from one build to the next.

What accumulates over passes belongs to you: the image, the pass count, and the statistics of
each pixel in SPPM. Only two library objects carry something from pass to pass. A guide learns
where to send photons, following Conty Estevez and Kulla (2020) [CK20 §3]. A cull mask holds
the points that the camera marked. Bracketed keys are listed in the
[references](../reference/references.md).

A restart therefore has three parts. You reset your own counters, you decide what happens to
the guide, and you fill the cull mask again.

## What to reset

| State | Kept by | After a change |
|---|---|---|
| The image and its pass count | You | Start again from zero |
| The pass in `csk::Radius::global(r0, alpha, pass)` | You | Pass 0 again, which returns the radius to `r0` |
| The `r`, `n` and `tau` of each pixel in SPPM | You | Set them to `r0`, 0 and 0 |
| The store and the map | The library | Nothing. The next build replaces the photons. |
| The guide | The library | Keep it, reset it or build it again |
| The cull mask | The library | Clear it and mark it, as in every pass |

`Radius::global` follows the radius sequence of Knaus and Zwicker (2011) [KZ11 eq. 15]. Its
`pass` counts from 0, so pass 0 has the radius `r0`. The three numbers of an SPPM pixel describe
the part of the scene that the pixel sees, following Hachisuka and Jensen (2009) [HJ09 §3.2].
They are stale after any change.

The loop below is the tutorial's, with a restart added. Names without `csk::` stand for your
renderer's own code.

```cpp
uint32_t k = 0; // passes since the last change, for the image and the radius
uint32_t g = 0; // photon passes since the guide was built or reset

for (;;) {
    Change const c = poll_changes();
    if (c.any) {
        k = 0;
        clear_image(); // and r, n and tau of each pixel, if your renderer uses SPPM
    }
    if (c.lights || c.geometry) {
        guide.reset(); // the next section says when a reset is enough
        g = 0;
    }
    if (g >= 1)
        guide.update(g);
    trace_photons(deposits, guide);
    if (!map.build(deposits, csk::Radius::global(r0, 2.0f / 3.0f, k)))
        return util::fail(dev);
    render_pass(map.view<csk::RgbPhoton>(), k);
    ++k;
    ++g;
}
```

The two counters differ on purpose. The count that `update` takes belongs to the guide. It
starts again at 1 only after a reset or a new build, and a camera move does not touch it.

## Keep, reset or rebuild the guide

A guide that you keep never makes the image wrong while its pairs still cover the scene. Every
cell keeps a positive probability, and you divide each photon's flux by it. A table that no
longer fits costs noise where a caustic moved. The image still converges to the same result.

| What changed | What to do with the guide |
|---|---|
| The camera | Keep it or reset it. The choice is yours. |
| A light or the geometry, and every caster is still inside its bounding sphere | Reset it or keep it |
| A caster left its bounding sphere | Build it again |
| A light or a caster was added | Build it again |
| A light now reaches the caster of a pair that you gave a prior of 0 | Build it again |

In the last three cases the guide aims no photons at some caustic, or at part of one, and that
light is missing from the image.

**Reset.** `guide.reset()` returns the probabilities to the priors. At update `g`, the priors
keep a share of 1 / (g + 1) [CK20 §5]. The count therefore starts again whenever the guide does.

**Reset on a GPU.** A guide built on the GPU device resets there with the same call. A GPU
guide that is a copy of a CPU guide is reset through the CPU guide.

```cpp
cpu_guide.reset();
gpu_guide.discard();         // drops the credits made before the reset
gpu_guide.upload(cpu_guide); // the priors
```

For a pairs guide, `reset()` on the GPU copy itself works only if the copy holds the guide's
visibility, which an upload with `CSK_GPU_GUIDE_VISIBILITY` gives it. Otherwise the call fails
with `CSK_ERROR_INVALID_OPERATION`. The [GPU reference](../reference/gpu.md) has the rule under
Copies between devices.

## The cull mask

A cull mask holds the lookup points of one pass, which must all be known before the photons
are stored. The method is from Kern, Brüll and Grosch (2023) [Kern23 §3.7]. Clear the mask and
mark it in every pass, as the SPPM guide shows.

After a camera move, trace the photons again before any lookup. A map built under the old mask
lacks the photons that the new points need.

A restart returns every radius to `r0`. If you raise `r0` above the radius that the mask was
made with, make a new `csk::CullMask` with the larger radius. The old mask stays correct,
because `mark` covers the wider ball, but it marks more slowly.

## Animation

Within one frame, timed deposits and timed lookups handle motion
([Motion blur](motion-blur.md)). From frame to frame, treat each frame as a change of the
scene. Each frame traces its own photons and builds its own maps. The guide is the only object
that can carry over, under the rules of the table above.

## Check your work

After a change, let the image converge. It must match a render of the new scene that starts
from fresh objects. A guide that you kept may change the noise of the first passes. It must not
change the converged image.

## Details

- **Freeing memory.** A CPU map keeps its memory between builds. A GPU map keeps at most its
  photon array ([GPU reference](../reference/gpu.md#memory)). `map.clear()` frees a map's
  memory.
- **Copies between devices.** An `upload`, `copy_from` or `download` of a map that has not been
  built again makes no CUDA call. You can leave those calls in the loop
  ([Several devices](multi-device.md)).
- **Views.** `map.view<R>()` is valid until the next build or clear. A guide's `view()` and
  `feedback()` are valid until its next build, update or reset. Fetch them again in every pass.
