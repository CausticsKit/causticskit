# Tutorial: caustics in your path tracer

This tutorial takes a working path tracer and adds caustics to it with a photon map. It assumes
that your path tracer sends shadow rays to its lights, which is also called next-event
estimation. Step 4 says what changes if it does not. You do not need to have used photon mapping
before, but [Photon mapping in ten minutes](../concepts/photon-mapping.md) will make every step
here familiar.

The finished program is [`examples/path_tracer.cpp`](../../examples/path_tracer.cpp). It is
about 240 lines, and about 50 of them are photon mapping. The code on this page is copied from
it, except for one snippet in step 2.

| Before: path tracing alone | After: with a photon map |
|:---:|:---:|
| ![The caustic is a scatter of bright pixels](../images/path-tracer-alone.png) | ![The caustic is clean and sharp](../images/path-tracer-photons.png) |

*Both images took 0.6 seconds on a laptop. Path tracing spent them on 200 samples per pixel.
The photon version spent them on 64 samples per pixel and 64 photon maps.*

## The plan

You will add four things to your renderer.

1. A photon tracer, which sends photons from the lights and stores the ones that form caustics.
2. A map build after each batch of photons.
3. A lookup at the matte surfaces your camera paths reach.
4. A rule that stops the path tracer from also rendering what the photons now render.

Then you will repeat all of it in a loop so that the image converges. Each repetition is called
a *pass*.

Two words are used throughout. A *specular* surface is a perfect mirror or clear glass. It
sends light from one direction into exactly one or two directions. A *matte* surface is any
other surface. Only matte surfaces can show a caustic, and only specular surfaces create the
ones this tutorial renders. [Glossy caustics with MIS](../guides/mis.md) covers rough reflectors.

## The starting point

The example's path tracer has the parts every path tracer has. Yours will have them under other
names.

| In the example | What it does |
|---|---|
| `intersect(o, d)` | Finds the nearest surface along a ray |
| `bsdf(h, wi)` | Evaluates a matte surface's BSDF, without the cosine |
| `sample_cosine(n, u1, u2)` | Samples a bounce direction on a matte surface |
| `scatter_glass(d, n, u)` | Reflects or refracts a ray at the glass |
| `direct(h, rng)` | Sends a shadow ray to the lamp |
| `radiance(o, d, rng, photons)` | Follows one camera path and returns its radiance |
| `util::Rng`, `util::parallel_for` | Random numbers and a parallel loop, from [`examples/util.h`](../../examples/util.h) |

The scene is a floor, a glass ball, a matte ball and a small spherical lamp.

## Step 0: link the library and make three objects

Add the library to your build ([Installing](../getting-started/install.md)) and include its
header.

```cpp
#include <causticskit/causticskit.hpp>
```

Then create the three objects that live as long as your renderer does.

```cpp
csk::Device const dev{csk::DeviceDesc()};
csk::PhotonDeposits<csk::RgbPhoton> deposits(dev);
csk::PhotonMap map(dev);
```

The device owns threads, memory and errors. The store, `deposits`, is where photons go while
you trace them. The map is the search structure built from them.
[How CausticsKit fits in your renderer](../concepts/overview.md) describes each in a paragraph.

## Step 1: trace photons

A photon starts on a light, travels like a ray, and is stored where it lands. The function below
traces one photon.

```cpp
void trace_photon(uint32_t k, uint32_t i, uint32_t n, Block& block) {
    util::Rng rng(k, i);
    float const z = 1.0f - 2.0f * rng.uniform(), phi = 2.0f * kPi * rng.uniform();
    float const r = std::sqrt(std::fmax(0.0f, 1.0f - z * z));
    Vec3f const normal{r * std::cos(phi), r * std::sin(phi), z}; // a uniform point of the lamp
    Vec3f o = kLamp.centre + normal * kLamp.radius;
    Vec3f d = sample_cosine(normal, rng.uniform(), rng.uniform());
    // A Lambertian emitter's power is its radiance x pi x its area.
    float const area = 4.0f * kPi * kLamp.radius * kLamp.radius;
    Vec3f const flux = kLampRadiance * (kPi * area / static_cast<float>(n));
    for (int bounce = 0; bounce < kMaxBounces; ++bounce) {
        Hit const h = intersect(o, d);
        if (h.kind == Kind::Glass) {
            o = h.p;
            d = scatter_glass(d, h.n, rng.uniform());
            continue;
        }
        if (h.kind == Kind::Matte && bounce > 0)
            block.push({h.p}, {-d, flux}); // the direction it arrived from
        return;
    }
}
```

Its arguments are the number `k` of the pass, the number `i` of the photon in that pass, the
number `n` of photons that the pass emits, and the block that receives the photon. `Block` is
the example's name for `csk::PhotonDeposits<csk::RgbPhoton>::Block`, which the end of this step
explains. The function has three parts.

**Emission.** Pick a point on the light and a direction away from it, as you would to sample
the light's emission. The photon's *flux* is its share of the light's power. With `n` photons in
the pass, each one starts with the light's power divided by `n`. Here `n` counts every photon
you emit, including the ones that are never stored.

For a light that is not a uniform diffuse emitter, the general form is

```
flux = emitted radiance × cos θ / (pdf of the point × pdf of the direction × n)
```

where θ is the angle between the direction and the light's normal. With several lights, choose
one with some probability and divide the flux by that probability too.

**The walk.** Follow the photon through the scene exactly as you follow a camera path. At each
specular surface, scatter it and multiply its flux by the same factor a camera path's
throughput would take, BSDF × cosine / pdf. In the example the glass chooses between reflection
and refraction with the Fresnel probability, so that factor is 1 and the flux does not change.

**The deposit.** When the photon reaches a matte surface after at least one specular bounce,
store it and stop. It stops because the light that it would carry onward is indirect light,
which your camera paths already find by bouncing.

```cpp
block.push({h.p}, {-d, flux});
```

The first pair of braces is the deposit's position. The second is the record, a
`csk::RgbPhoton`, which holds two things your lookup will need. One is the direction the photon
arrived from, pointing away from the surface, which is why it is `-d`. The other is the flux.

Positions, directions and flux are `csk::Vec3f`, the library's small vector type with members
`x`, `y` and `z`. If your renderer has a vector type of its own, convert where you push and
where you read a record, as in `block.push({csk::Vec3f{p.x, p.y, p.z}}, {...})`. The record can
also be a struct of your own, as long as it is trivially copyable. Only the position must be a
`csk::Vec3f`.

A photon that reaches a matte surface with no specular bounce is dropped (`bounce > 0`). It
carries direct light, and your shadow rays already render direct light. Step 4 returns to this.

### Tracing on all threads

Photons are independent, so trace them in parallel. Each parallel task asks the store for a
*block* and pushes into it.

```cpp
util::parallel_for(blocks, [&](uint32_t b) {
    auto block = deposits.block(b);
    for (uint32_t i = b * block_size; i < (b + 1) * block_size; ++i)
        trace_photon(k, i, blocks * block_size, block);
});
```

Two habits keep the result identical from run to run, whatever the number of threads. Number
the blocks by task, not by thread. Seed each photon's random numbers from its own index, as
`util::Rng rng(k, i)` does with the pass `k` and the photon `i`.

## Step 2: build the map

When every block has gone out of scope, build the map.

```cpp
if (!map.build(deposits, csk::Radius::knn()))
    return util::fail(dev);
Photons photons = map.view<csk::RgbPhoton>();
```

`build` moves the photons out of the store, sorts them for fast search, and gives each photon
a radius. The store is empty afterwards and ready for the next batch.

`csk::Radius::knn()` is the easiest choice for a first image, because it needs no number from
you. Each photon's radius becomes the distance to its 16th nearest neighbour. The finished
example uses another radius, which step 5 introduces, so this snippet differs from the file.

If the build fails, it returns false, the map is empty, and `dev.error(&message)` gives the
reason. The usual reason is memory. A renderer can report the message and carry on without
caustics.

`map.view<csk::RgbPhoton>()` returns a small handle that the lookups take. The example calls
its type `Photons` and passes a pointer to it down to the camera paths. The pointer is null when
the example renders without photons.

## Step 3: gather on camera paths

In your path tracer's loop, find the place where a path has hit a matte surface and you compute
direct lighting. Add the gather next to it.

```cpp
L = L + beta * direct(h, rng);
if (photons) // w already includes 1 / (pi r^2), and the BSDF takes no cosine
    csk::gather(*photons, csk::Query{h.p}, csk::Kernel::Uniform, [&](uint32_t i, float w) {
        L = L + beta * bsdf(h, (*photons)[i].dir) * (*photons)[i].flux * w;
    });
```

`csk::gather` calls the lambda once for each photon whose radius reaches the point `h.p`. The
lambda receives the photon's index `i` and its weight `w`. `csk::Kernel::Uniform` weighs every
photon inside the radius equally, and [Choosing a radius](../guides/radius.md) describes the
other kernels. Each photon adds

```
path throughput × BSDF(photon direction, camera direction) × flux × w
```

Two details are easy to get wrong.

- **No cosine.** A path tracer multiplies the BSDF by the cosine of the incoming angle. Here
  you must not. The photons have already accounted for it, because a surface tilted away from
  the light catches fewer photons on each unit of its area. If your BSDF function returns the
  product, divide the cosine out.
- **No division by area.** The weight `w` already contains the 1 / (π r²) of the density
  estimate, along with the kernel's shape.

Lookups only read the map, so any number of threads can gather at the same time.

If you run the renderer now, the caustic is there, but the path tracer still finds the same
light by chance. The caustic is counted twice on average, and it is speckled with bright pixels.
The next step fixes that.

## Step 4: count every path once

Light can now reach the image in two ways, and some light arrives both ways. Each light path
needs exactly one owner.

![Three sketches: direct light and light seen through glass belong to the path tracer, and
light focused by glass onto a matte surface belongs to the photon map.](../images/paths.svg)

The photon side of the rule is already in place. Step 1 stores a photon only if it passed a
specular surface before it landed, so the map holds caustics and nothing else.

The camera side concerns one event, a camera path that hits the light by chance. Whether to add
the light's emission depends on how the path got there.

| The path reached the light | Add the emission? | Why |
|---|---|---|
| straight from the camera, or from the camera by specular bounces | Yes | Nothing else renders it |
| straight from a matte surface | No | The shadow ray at that surface counted it |
| from a matte surface by specular bounces | No | The photons at that surface counted it |

A specular bounce is a reflection off a mirror or off glass, or a refraction through glass. The
first two rows are what a path tracer with shadow rays does anyway. If your path tracer has no
shadow rays, the second row becomes Yes, and nothing else changes. The third row is the one new
rule. The example tracks it with two flags, which the finished function below sets.

```cpp
Vec3f radiance(Vec3f o, Vec3f d, util::Rng& rng, Photons const* photons) {
    Vec3f L{}, beta{1.0f};
    bool matte_before = false;   // the path has left a matte surface
    bool specular_bounce = true; // the last bounce was specular (true for the camera ray too)
    for (int bounce = 0; bounce < kMaxBounces; ++bounce) {
        Hit const h = intersect(o, d);
        if (h.kind == Kind::None)
            break;
        if (h.kind == Kind::Lamp) {
            // Seen directly or by specular bounces. From a matte surface, the shadow ray has
            // counted it, and from one by specular bounces the photons have.
            if (specular_bounce && !(photons && matte_before))
                L = L + beta * kLampRadiance;
            break;
        }
        o = h.p;
        if (h.kind == Kind::Glass) {
            d = scatter_glass(d, h.n, rng.uniform());
            specular_bounce = true;
            continue;
        }
        L = L + beta * direct(h, rng);
        if (photons) // w already includes 1 / (pi r^2), and the BSDF takes no cosine
            csk::gather(*photons, csk::Query{h.p}, csk::Kernel::Uniform, [&](uint32_t i, float w) {
                L = L + beta * bsdf(h, (*photons)[i].dir) * (*photons)[i].flux * w;
            });
        d = sample_cosine(h.n, rng.uniform(), rng.uniform());
        beta = beta * h.albedo; // BSDF x cos / pdf
        matte_before = true;
        specular_bounce = false;
    }
    return L;
}
```

`specular_bounce` is the flag that most path tracers already keep to decide the first two rows.
`matte_before` becomes true at the first matte bounce and stays true.

## Step 5: make it converge

One photon map gives a blurred caustic, because the radius is fixed. *Progressive photon
mapping* repeats the whole process with new photons and a smaller radius each time, and
averages the images. The result converges to the exact caustic.

The example's main loop does this. Each pass traces photons, builds a map and renders one
sample per pixel.

```cpp
for (uint32_t k = 0; k < passes; ++k) {
    Photons photons;
    if (use_photons) {
        // 1. Trace the pass's photons. Each task fills its own block.
        util::parallel_for(blocks, [&](uint32_t b) {
            auto block = deposits.block(b);
            for (uint32_t i = b * block_size; i < (b + 1) * block_size; ++i)
                trace_photon(k, i, blocks * block_size, block);
        });
        // 2. Build the map. The radius shrinks pass by pass, so the average converges [KZ11].
        if (!map.build(deposits, csk::Radius::global(r0, 2.0f / 3.0f, k)))
            return util::fail(dev);
        photons = map.view<csk::RgbPhoton>();
    }
    // 3. One camera path a pixel, which looks the map up from any thread.
    util::parallel_for(kHeight, [&](uint32_t y) {
        for (uint32_t x = 0; x < kWidth; ++x) {
            util::Rng rng(k | 1u << 31, y * kWidth + x); // apart from the photons' streams
            float const sx = 2.0f * (static_cast<float>(x) + rng.uniform()) - kWidth;
            float const sy = 2.0f * (static_cast<float>(y) + rng.uniform()) - kHeight;
            Vec3f const d = normalize(forward + (right * sx + up * sy) * tan_half);
            Vec3f const L = radiance(eye, d, rng, use_photons ? &photons : nullptr);
            image[y * kWidth + x] = image[y * kWidth + x] + L / static_cast<float>(passes);
        }
    });
}
```

The only change to the library calls is the radius.

```cpp
csk::Radius::global(r0, 2.0f / 3.0f, k)
```

Every photon of pass `k` gets the same radius. It starts at `r0` and shrinks with each pass, on
the schedule of Knaus and Zwicker (2011), which the [references](../reference/references.md)
list as KZ11.

- **`r0`** is the first pass's radius, in your scene's units. The example uses 0.04, about three
  pixels wide on its floor. A larger value gives a smoother, blurrier image at first. A smaller
  one gives a sharper, noisier image at first. Both converge.
- **`2.0f / 3.0f`** sets how fast the radius shrinks. It is the usual value, and you can leave
  it alone.

The example emits about a million photons in each pass. One photon for each pixel of the image,
which is pbrt's default, is a good start for your renderer.

Each build replaces the previous map, so memory holds one pass of photons at a time.

| 1 pass | 8 passes | 512 passes |
|:---:|:---:|:---:|
| ![A noisy caustic](../images/caustic-1.png) | ![A cleaner caustic](../images/caustic-8.png) | ![A smooth caustic](../images/caustic-512.png) |

*The caustic after 1, 8 and 512 passes, enlarged and darkened.*

## Check your work

A correct integration changes how fast the image converges, never what it converges to. Render
the same scene twice for a long time, once with photons and once by path tracing alone, and
compare the mean brightness of the two images, and of the region around the caustic.

Path tracing alone converges slowly on a small light, which is the reason for this whole
exercise. For the comparison, make the light large. With the example's lamp five times larger,
which is a radius of 1.0 in the last row of `kSpheres`, the two images agreed to 0.01% in
overall mean, and no 40 × 40 pixel tile differed by more than 1.7%.

In the example, `example_path_tracer 256` renders 256 passes with photons, and
`example_path_tracer 4096 pt` renders 4096 samples by path tracing alone.

If the images disagree, the table below covers the usual causes, and
[Troubleshooting](../guides/troubleshooting.md) covers more.

| What you see | Likely cause |
|---|---|
| The caustic is too bright by a constant factor | The flux is divided by the photons stored, not the photons emitted |
| The caustic is about twice as bright and speckled | The path tracer still adds the emission in the third row of step 4's table |
| The caustic darkens toward grazing light | The BSDF still includes the cosine |
| Everything lit directly is too bright | Photons without a specular bounce are stored |
| The caustic is missing | Photon directions point the wrong way, so the BSDF returns zero |

## What a larger renderer needs

The example leaves out several things that a full renderer has. Each is a small addition.

- **Russian roulette** in the photon walk. `csk::roulette_survival` gives the survival
  probability that keeps photon flux even ([Conventions](../reference/conventions.md#tracing-photons)).
- **Shading normals and refraction.** A photon's flux scatters slightly differently from a
  camera path's radiance at these two. `csk::adjoint_shading_factor` and
  `csk::adjoint_refraction_scale` are the corrections
  ([Conventions](../reference/conventions.md#tracing-photons)).
- **A maximum path length.** If your camera paths are cut at a fixed number of bounces, the
  photon and camera halves of a path must be cut together
  ([Conventions](../reference/conventions.md#path-length)).
- **Surfaces with a specular coat over a matte base.** Treat each bounce by the lobe that was
  sampled there.
- **Fewer lookups.** Gathering only at the first matte surface of each camera path costs fewer
  lookups. The third row of step 4's table then applies only to that surface.

From here, the guides take over. [Choosing a radius](../guides/radius.md) is the natural next
one, and [Guided emission](../guides/guiding.md) matters as soon as your scenes are larger than
a tabletop.
