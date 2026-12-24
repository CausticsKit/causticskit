# Troubleshooting

Photon mapping rarely crashes when something is wrong. It produces an image that is too bright,
too dark or too blurry. This page lists the symptoms, their usual causes and the fixes.

## Start with a reference

Most of the checks below need something to compare with. Render the scene by path tracing
alone, for long enough to be clean, and compare the mean brightness of regions of the two
images. Path tracing converges slowly on caustics from small lights, so for the test, make the
lights large. The [tutorial](../tutorials/path-tracer.md#check-your-work) describes the
comparison.

Two quick numbers also help. `map.size()` is the number of photons the last build stored. Inside
a lookup's lambda, count the calls to learn how many photons each lookup finds.

## The caustic is missing

| Check | Explanation |
|---|---|
| Is `map.size()` zero? | No photon was stored. Either none reached a matte surface after a specular bounce, or the build failed. Test the return value of `build`. |
| Are all blocks destroyed before `build`? | A block hands its last photons to the store when it is destroyed. A block that is still alive has not handed over its last photons. |
| Does the photon direction point away from the surface? | The record's direction is where the photon came from, `-d` for a photon travelling along `d`. If it points into the surface, a BSDF returns zero. |
| Does `view<R>()` name the record type of the store? | A view whose record type has another size is empty. |
| Is the map built with `Radius::per_query()`? | Then every lookup must set `Query::r`. A lookup without it finds nothing. |
| Is `r0` far too small for the scene? | A lookup then finds a photon only by luck, and the image shows isolated dots. Start with a few pixels' width. |

## The caustic is too bright or too dark

| What you see | Likely cause |
|---|---|
| Wrong by a constant factor everywhere | The flux at emission. It is the light's power divided by the photons emitted in the pass, not the photons stored. [Conventions](../reference/conventions.md#a-photons-flux) has the formula for the common lights. |
| Brightness changes when you change the radius | The weight is used wrongly. The lookup's weight already includes the division by the disc's area. |
| About twice as bright, with bright speckles | The path tracer still renders the caustic paths too. See step 4 of the [tutorial](../tutorials/path-tracer.md). |
| Darker where the light arrives at a grazing angle | The BSDF is multiplied by the cosine. In a photon lookup it must not be. |
| Wrong by a constant factor on surfaces under water or inside glass | The BSDF divides refracted radiance by the squared index of refraction, which is wrong for photons. See [Conventions](../reference/conventions.md#tracing-photons). |
| Directly lit surfaces are too bright, the caustic is right | Photons that reached a matte surface without a specular bounce are stored, so direct light is counted twice. |
| Brightness drifts with the number of passes | Each pass must be weighted equally. With N passes, each adds 1/N of its image. |

## The caustic is blurry

- With `Radius::knn`, the radius does not shrink from pass to pass. Use `Radius::global` for
  progressive rendering.
- With `Radius::global`, check that the `pass` argument increases by one for each build.
- `r0` may be larger than it needs to be. Halve it and compare.
- A photon in a sparse region can have a large radius under `knn`. Limit every lookup with
  `Query::r` ([Choosing a radius](radius.md)).

## The image is noisy or blotchy

- **Soft blotches** come from too few photons under a large radius. Trace more photons per pass
  or render more passes.
- **Sparse dots** come from a radius that is too small for the number of photons. Increase `r0`.
- **Bright isolated pixels** that never fade are the path tracer finding caustic paths by
  chance. The rule in step 4 of the [tutorial](../tutorials/path-tracer.md) is not applied on
  some path. If the caster is glossy rather than perfectly specular, both methods legitimately
  render the path, and [Glossy caustics with MIS](mis.md) combines them.
- **Noise that barely improves** in a large scene means most photons land where the camera does
  not look. [Guided emission](guiding.md) fixes this.

## Light leaks through walls and around corners

A lookup collects the photons inside a sphere around the point. The sphere does not know about
surfaces, so it can reach photons on the far side of a thin wall or around a corner. The leak
shrinks with the radius, and you can remove it with the lookup's last argument, a test that each
candidate photon must pass.

```cpp
auto arrived_in_front = [&](uint32_t i) { return dot(photons[i].dir, h.n) > 0.0f; };
csk::gather(photons, csk::Query{h.p}, csk::Kernel::Uniform, visit, arrived_in_front);
```

This test rejects photons that arrived from behind the surface, which removes leaks through
thin walls. To remove leaks around corners as well, store the surface normal in your photon
record and reject photons whose normal differs from the lookup's [Kern23 §3.6].

Rejected photons are skipped before any weight is computed, so the weights of the photons that
remain do not change.

## Edges of surfaces are too dark

Near the edge of a surface, part of the lookup disc hangs over empty space where no photon can
land. The estimate still divides by the whole disc's area. This darkening shrinks with the
radius and disappears as a progressive render converges.

## The image differs from run to run

The library's builds and lookups are deterministic. Differences come from how photons are
assigned to blocks or seeded.

- Number blocks by task, not by thread.
- Seed each photon's random numbers from the pass and the photon's index, not from the thread.

[Determinism](../reference/determinism.md) has the full rules.

## A build fails or the program crashes

- When `build` returns false, `Device::error` gives the reason.
  [Threads, memory and errors](threads-memory-errors.md) explains each code.
- A view is invalid after its map is built again or cleared. Take a new view after every build.
- Only one thread at a time may push into a block. Give each task its own.
- `build` must not run while other threads still push or look up.

## Rendering is slow

- Compile your renderer with optimisation. The lookups are templates that compile into your
  code, so a debug build of your renderer makes them slow even if the library is a release
  build.
- A lookup's cost grows with the number of photons it finds. If each lookup finds hundreds, the
  radius is larger than it needs to be.
- `Radius::knn` searches for every photon's neighbours during the build. `Radius::global` and
  `Radius::per_query` do not.
- [Performance](../performance.md) has measured build and lookup times to compare with.

## Still stuck

Open an [issue](https://github.com/CausticsKit/causticskit/issues). Include the image you get,
the reference, the number of photons per pass, the radius policy and the kernel.

Bracketed keys refer to the [references](../reference/references.md).
