# Choosing a radius

Every photon lookup averages the light over a small disc. The radius of that disc is the main
quality setting of a photon map. This page explains what the radius does, the four ways the
library can set it, and the kernels that shape the average. It assumes you have read the
[tutorial](../tutorials/path-tracer.md).

## The short answer

| Your situation | Use |
|---|---|
| A first image, or a single pass, with nothing to tune | `csk::Radius::knn()` |
| Progressive rendering that converges to the exact image | `csk::Radius::global(r0, 2.0f / 3.0f, pass)` |
| Each lookup knows its own radius, as in SPPM or with pixel footprints | `csk::Radius::per_query()` |
| Each photon knows its own radius | `csk::Radius::deposited()` |

The choice is the second argument of `PhotonMap::build`.

## What the radius does

A large radius gives a smooth and blurred result, and a small radius gives a sharp and noisy
one ([Photon mapping in ten minutes](../concepts/photon-mapping.md)). More photons make both
problems smaller. Shrinking the radius while the photon count grows is what makes a progressive
render converge.

## A radius from the neighbours: `knn`

```cpp
map.build(deposits, csk::Radius::knn());           // the 16th nearest neighbour
map.build(deposits, csk::Radius::knn(32, 0.5f));   // the 32nd, and never above 0.5
```

The first argument, `np`, is a number of neighbours, 16 by default. Each photon's radius is the
distance to its `np`-th nearest neighbour. Where photons are dense,
as inside a caustic, the radius is small and the caustic stays sharp. Where they are sparse, the
radius is large and the result stays smooth. The radius adapts to the scene, so you do not need
to know the scene's size.

The second argument caps the radius. A photon with fewer than `np` neighbours inside the cap
gets the cap. Without a cap, an isolated photon gets a large radius. Combine `knn` with
`Query::r`, described [below](#limiting-the-radius-at-the-lookup), to keep such photons from
blurring the image.

Use `knn` for single-pass rendering and for your first experiments. Its radius does not shrink
from pass to pass. Averaging many passes therefore removes noise but not blur.

[`examples/caustic_map.cpp`](../../examples/caustic_map.cpp) uses this policy.

## One shrinking radius: `global`

```cpp
map.build(deposits, csk::Radius::global(r0, 2.0f / 3.0f, pass));
```

Every photon of a pass has the same radius. The first pass (`pass` = 0) uses `r0`, and each
later pass uses a slightly smaller one. The average of all passes converges to the exact image.
This is progressive photon mapping in the form of Knaus and Zwicker (2011) [KZ11]. The build is also
faster, because it does not search for neighbours ([measured](../performance.md#what-to-expect)).

**`r0`** is a length in your scene's units. A good start is the width of a few pixels at the
surfaces where caustics appear. If the first passes look blotchy, increase it. If caustics stay
smeared for many passes, decrease it. Every value converges.

**`alpha`**, the second argument, lies between 0 and 1 and sets how fast the radius shrinks. The
squared radius is multiplied by (i + alpha) / (i + 1) after pass i, counting from 1. A smaller
alpha shrinks faster, which removes blur sooner and noise later. The usual value is 2/3. With
it, the radius is 71% of `r0` in the 10th pass, 49% in the 100th and 33% in the 1000th.

**`dims`**, an optional fourth argument, is 2 on surfaces. [Volumes](volumes.md) explains the
other values.

`csk::radius::global(r0, alpha, pass, dims)` returns the same radius as a number, if your
renderer wants to know it.

[`examples/progressive.cpp`](../../examples/progressive.cpp) and
[`examples/path_tracer.cpp`](../../examples/path_tracer.cpp) use this policy.

## A radius at each lookup: `per_query`

```cpp
map.build(deposits, csk::Radius::per_query());

csk::Query q{point};
q.r = pixel_radius;                       // required: finite and above 0
csk::gather(photons, q, csk::Kernel::Uniform, visit);
```

The photons carry no radius. Each lookup brings its own in `Query::r`. A lookup without one
finds nothing.

Use it when the radius belongs to the camera side.

- In stochastic progressive photon mapping, each pixel keeps its own shrinking radius
  ([guide](sppm.md)).
- A renderer that tracks the pixel's footprint along the camera path can use it as the radius.
  The footprint comes from ray differentials [Ige99] or ray cones [AM19, AM21], which your
  renderer computes. The library takes the radius as a plain number.

## A radius stored with each photon: `deposited`

```cpp
block.push({position, radius}, record);
map.build(deposits, csk::Radius::deposited());
```

The second field of a deposit is its radius, and the build keeps it. Use this policy when the
photon side knows the right radius, for example from the cone of directions that a guide sampled
([Guided emission](guiding.md)) or from photon differentials [Sch07].

A photon with radius 0 is never found. A negative or NaN radius makes the build fail.

## Limiting the radius at the lookup

Under any policy, a lookup can pass `Query::r` to limit the radius of every photon it finds.

```cpp
csk::Query q{point};
q.r = pixel_radius;     // no photon's radius exceeds this for the lookup
```

Each photon then uses the smaller of its own radius and `q.r`. This keeps a lookup from blurring
over more than, say, a pixel's footprint, even where the photons' own radii are large. Conty
Estevez and Kulla (2020) use it this way [CK20 §6.1].

## Kernels

The kernel decides how much each photon counts depending on its distance d from the lookup
point. It is the third argument of `csk::gather` and `csk::pick`.

| Kernel | Weight at distance d, for radius r | Character |
|---|---|---|
| `csk::Kernel::Uniform` | 1 / (π r²) | Every photon inside the radius counts equally. Lowest noise. |
| `csk::Kernel::Cone` | 3 (1 − d/r) / (π r²) | Photons near the point count more. Sharper at the same radius, slightly noisier. Jensen's cone filter [Jen01c §2.3.2]. |
| `csk::Kernel::Biweight` | 3 (1 − d²/r²)² / (π r²) | A smooth weight that reaches zero at the radius. The usual choice in volumes [Jar08]. |

Every kernel includes the division by the disc's area, so the weight a lookup hands you needs
no further scaling. A photon counts only when d is strictly less than r.

All three converge to the same image. The surface examples use `Cone` with `knn` and `Uniform`
with `global`. For `csk::pick`, prefer `Uniform`, which is more efficient there.

## Check your work

With `Radius::global`, render for many passes and compare with a path-traced reference, as the
[tutorial](../tutorials/path-tracer.md#check-your-work) describes. The two images should agree
everywhere, including the edges of caustics. If edges stay soft, check that `pass` increases
from one build to the next.

Bracketed keys refer to the [references](../reference/references.md).
[Conventions](../reference/conventions.md#radii-kernels-and-weights) has the exact rules for
infinite radii and for weights that are not finite.
