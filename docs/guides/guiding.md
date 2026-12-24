# Guided emission

This guide shows how to aim photons where the camera needs them, so that each pass wastes fewer
of them. You need it once your scenes are larger than a tabletop or have many lights. It assumes
you have finished the [tutorial](../tutorials/path-tracer.md).

The method is the photon guiding of Conty Estevez and Kulla (2020) [CK20 §4-5], which the
[references](../reference/references.md) list. The complete program is
[`examples/guided.cpp`](../../examples/guided.cpp), and the steps below copy its code.

## Why uniform emission wastes photons

The tutorial's photon tracer sends photons in every direction the lamp shines. In its small
scene this works, because the glass ball fills a good part of what the lamp sees.

A larger scene changes the odds. A photon is useful only if it hits a caster, then lands on a
receiver, and a camera path looks it up there. Put the same ball in a large room, and most
photons miss it. Light the room with a hundred lamps, and most photons leave lamps that are
nowhere near it. Of the photons that do form a caustic, many land where the camera cannot see.

Emitting more photons works, but the cost grows with the waste. If one photon in a thousand is
useful, you trace a thousand to keep one.

## The idea: aim the photons, then learn from the lookups

![Photon emission without and with a guide](../images/guiding.svg)

**Aim at the casters.** A caustic starts when a photon hits a caster, so a photon that leaves
the light in any other direction cannot form one. You give the library a bounding sphere around
each caster. Seen from a light, that sphere covers a cone of directions, and the guide sends
photons only into such cones. One light and one caster form a *pair*, and the API calls the
light an *emitter*.

**Learn which directions the camera sees.** Inside a cone, some directions miss the caster, and
others form a caustic that the camera cannot see. The guide therefore lays a grid over each
cone, with 16 × 16 *cells* by default, and keeps a probability for each cell. Each photon
remembers the cell it left through. When a camera path looks the photon up, your renderer
*credits* that cell with the light the photon added to the pixel. Before the next pass, the
guide turns the credits into new probabilities, so cells whose photons reached the image receive
more photons. This signal is the method's *visibility feedback* [CK20 §5].

**Divide the flux by the probability.** If the guide sends three times as many photons in a
direction, each must carry a third of the flux, or the caustic becomes three times too bright.
You therefore divide a guided photon's flux by the probability density of its direction. The
image converges to the same result as before, and only its noise changes.

## Guiding the example scene

`examples/guided.cpp` is [`progressive.cpp`](../../examples/progressive.cpp), the loop of the
tutorial's step 5, with a guide added. Its scene, the `s` of the code below, is the one in
[`examples/scene.h`](../../examples/scene.h). It has one point light and one mirror, so the
guide has one pair. The example uses the pairs guide, which is the first of three kinds.

### Step 1: describe the pair and build the guide

```cpp
// One pair [CK20 4.1]: the light and the mirror's bounding sphere. A lone pair's prior is 1.
CSKEmitter const light{0, 0};
CSKCaster const mirror{1, {s.centre.x, s.centre.y, s.centre.z}, csk::length(s.u + s.v)};
float const prior = 1.0f;
csk::Guide guide(dev);
csk::GuideDesc desc = csk::GuideDesc::pairs(&light, 1, &mirror, 1, &prior);
desc.n_photons = n; // fewer cells where photons are few [CK20 4.3]; 16^2 here
if (!guide.build(desc))
    return util::fail(dev);
```

- **`CSKEmitter`** holds your own id for the light, which the guide hands back when it chooses
  this light. Its second field is nonzero for an infinite light, such as a sun.
- **`CSKCaster`** holds your own id for the caster and its bounding sphere. The sphere must
  contain the whole caster. The guide never aims at a part that sticks out, so the caustic from
  that part would be missing.
- **`prior`** is the guide's first guess at the share of photons a pair deserves. There is one
  prior for each pair, and with a single pair any positive number works.
- **`desc.n_photons`** is the number of photons you emit in each pass.

Build the guide once for a scene.

### Step 2: emit each photon through the guide

```cpp
csk::guide::GuideView const g = guide.view();
{
    auto block = deposits.block(0);
    for (uint32_t i = 0; i < n; ++i) {
        util::Rng rng(k, i);
        csk::Vec2f const u_point{rng.uniform(), rng.uniform()};
        csk::Vec2f const u_dir{rng.uniform(), rng.uniform()};
        csk::guide::Sample const l = csk::guide::sample(g, u_point, u_dir);
        if (!l)
            continue;
        csk::guide::Aim const a = csk::guide::aim(g, l, s.light);
        s.walk(a.dir, csk::Vec3f(s.intensity * a.power_scale / static_cast<float>(n)),
               [&](csk::Vec3f x, csk::Vec3f wi, csk::Vec3f flux) {
                   block.push({x}, {wi, flux, l.id});
               });
    }
}
```

`guide.view()` returns a small handle that the sampling functions read, like a map's view. You
draw four uniform random numbers for each photon, because the library draws none of its own.

- **`csk::guide::sample`** chooses a pair and a cell for one photon. A guide that holds nothing,
  for example after a failed build, returns a sample that converts to false.
- **`csk::guide::aim`** turns the cell into a direction. Its third argument is the point on the
  light that the photon leaves from. It returns the photon's origin and direction, and the
  factor `a.power_scale`.
- **`s.walk`** is the example's photon walk. It follows the photon from the light along `a.dir`
  and calls the function it is given where the photon lands on the floor after the mirror.
- **`l.id`** is the photon's cell. It goes into the record, whose third field in
  `csk::RgbPhoton` is `guide`. A record type of your own needs a `uint32_t` field for it.

The photon's flux is the light's intensity toward `a.dir`, times `a.power_scale`, divided by the
number of photons the pass emits. The *intensity* is the power the light sends per unit of solid
angle. The factor `a.power_scale` is the solid angle of the cone divided by the guide's
probability density for the photon's cell, so it holds the division that keeps the image
correct.

A light inside a caster's bounding sphere gets the whole sphere of directions as its cone. The
example's light is such a light, so its cone has a solid angle of 4π in every pass. In the
first pass the density is 1 in every cell. The factor is then 4π, and the pass is the same as
unguided emission.

### Step 3: credit the cell at every lookup

```cpp
auto const view = map.view<csk::RgbPhoton>();
csk::guide::FeedbackView const feedback = guide.feedback();
float const f = s.albedo / csk::pi<float>;
csk::Luminance const rec709{{0.2126f, 0.7152f, 0.0722f}};
for (uint32_t i = 0; i < scene::kPixels; ++i)
    csk::gather(view, csk::Query{s.pixel(i)}, csk::Kernel::Uniform,
                [&](uint32_t j, float w) {
                    csk::Vec3f const c = view[j].flux * (w * f); // this pass's
                    csk::guide::credit(feedback, csk::guide::Channel::Surface,
                                       view[j].guide, rec709(c));
                    img[i] = img[i] + c / static_cast<float>(passes);
                });
```

`guide.feedback()` returns a handle on the credits, and `csk::guide::credit` adds one positive
number to the photon's cell. The example credits the luminance of `c`, which is what photon `j`
adds to the pixel. `csk::Luminance` holds the luminance weights of your colour space, because
the library assumes none.

In a path tracer, credit the whole term that the lookup adds to the pixel, including the
camera path's throughput. A photon seen dimly through several bounces then earns less credit
than one seen directly. Any number of threads can credit at the same time.

### Step 4: update the guide before each later pass

```cpp
for (uint32_t k = 0; k < passes; ++k) {
    if (k > 0 && !guide.update(k)) // folds in the credits so far
        return util::fail(dev);
    csk::guide::GuideView const g = guide.view();
```

`guide.update(k)` turns the credits so far into the probabilities for pass `k`. Call it before
you trace the photons of every pass but the first. The first pass uses the priors, and
`update(0)` is an error. An update invalidates the handles from `view()` and `feedback()`, so
take both again in each pass.

`example_guided` prints how many photons its first and its last pass stored, so you can watch
the guide learn.

## Scenes with several lights and casters

**A prior for each pair.** The prior of emitter `e` and caster `c` is
`priors[e * n_casters + c]`. The first pass divides the photons among the pairs by the priors
alone, and in pass `k` the priors keep a share of 1 / (k + 1) [CK20 eq. 7]. A pair whose prior
is 0 never emits, so give a positive prior to every pair that could form a visible caustic. The
method's own prior [CK20 §4.2] is `csk::guide::ck20_prior(omega, p, w)`.

- `omega` is the solid angle of the caster's bounding sphere seen from the camera, which
  `csk::guide::sphere_solid_angle(camera_position, centre, radius)` computes.
- `p` is the mean pdf, per unit of solid angle, of a few samples of the light taken from the
  caster's centre with your own light sampling.
- `w` is the mean of radiance / pdf over the same samples, as one number.

**The first-hit test.** Two pairs that share a light can have cones that overlap, and both emit
along the shared directions. A light path that starts there would be counted twice. The method
therefore keeps a photon only if the first surface it hits is the caster it was aimed at
[CK20 §4.1].

```cpp
Hit const h = intersect(a.origin, a.dir); // your renderer's own
if (l.target != csk::kNone && h.caster_id != l.target)
    continue; // another pair owns this path
```

`l.target` is the id you gave in `CSKCaster`. The example needs no test, because it has one
caster.

**Lights that are not points.** For an area light, choose the point on the light with
`l.u_point` and pass it to `aim`. For an infinite light, choose the direction in which its light
travels with `l.u_point`, and call `aim_infinite`.

```cpp
csk::guide::Aim const a =
    l.infinite ? csk::guide::aim_infinite(g, l, light_direction(l.light, l.u_point),
                                          scene_centre, scene_radius)
               : csk::guide::aim(g, l, light_point(l.light, l.u_point));
```

`light_direction` and `light_point` stand for your own light sampling, and `scene_centre` and
`scene_radius` for a sphere that bounds your scene. `aim_infinite` starts the photon outside
that sphere, on a disc that covers the caster's bounding sphere. Move the origin of a photon
from an area light off the surface, as for any ray.

## The three kinds of guide

| Guide | Made with | What it does | Use it when |
|---|---|---|---|
| Pairs | `csk::GuideDesc::pairs` | Aims photons at the casters' bounding spheres and learns inside each cone | You can list the casters, and your photon map holds caustics only, as in the tutorial |
| Caster-free pairs | `csk::GuideDesc::caster_free` | Keeps each light's own emission and learns which parts of it the camera sees | You cannot list the casters, or you also store photons whose first hit is not a caster |
| Power | `csk::GuideDesc::power` | Chooses each light in proportion to its power and learns nothing | You want a baseline, or a learning guide does not fit in memory |

A learning guide needs enough photons in each pair to learn from. With tens of thousands of
lights, use the power guide.

**Caster-free pairs.** Each light is one pair, and the grid covers the light's own emission in
place of a cone.

```cpp
csk::GuideDesc desc = csk::GuideDesc::caster_free(light_weights, n_lights);
desc.n_photons = photons_per_pass;
```

`light_weights` holds one prior for each light, for example its power. `l.light` is the light's
number, counted from 0. Emission differs from the pairs guide in three ways.

1. Do not call `aim`. Emit with your own light sampling, and give it `l.u_point` and `l.u_dir`
   as its random numbers.
2. Divide the flux by `l.density`.
3. Skip the first-hit test.

The guide steers the photon through `l.u_dir` alone, so `l.u_dir` must be the pair of numbers
that sets the photon's direction. Which pair that is can depend on the kind of light.

**Power.** A pairs guide keeps a grid for every pair, and its build fails if that memory exceeds
the device's budget. Your renderer can then fall back to a power guide.

```cpp
bool const aimed = guide.build(desc);
if (!aimed && !guide.build(csk::GuideDesc::power(emitters.data(), n_emitters, powers)))
    return report(dev); // your renderer's own
```

`powers` holds one power for each emitter. Call `aim` only where `aimed` is true, because a
power guide has no pairs to aim at. Otherwise emit as with a caster-free guide. `l.density` is
then the probability of the chosen light. `l.id` is `csk::kNone`, which `credit` ignores, and
`update` changes nothing, so the rest of the loop serves all three guides.

## The flux of a guided photon

The table gives a photon's flux as it leaves the light. In every row, n is the number of photons
the pass emits, stored or not.

| Guide and light | Flux |
|---|---|
| Pairs, point light | intensity toward `a.dir` × `a.power_scale` / n |
| Pairs, area light | emitted radiance toward `a.dir` × cos θ / pdf of the point × `a.power_scale` / n |
| Pairs, infinite light | radiance from the chosen direction / pdf of that direction × `a.power_scale` / n |
| Caster-free pairs, or power | emitted radiance × cos θ / (pdf of the point × pdf of the direction × `l.density` × n) |

The last row is the general form from the tutorial's step 1, divided by `l.density`. For an
infinite light, `a.power_scale` is the area of the disc divided by the probability density, so
it multiplies a power per unit of area. A sun shines from one direction, and its radiance / pdf
is then the power it sends through a unit of area that faces it. After emission, the flux
changes at each bounce as in the tutorial
([Conventions](../reference/conventions.md#a-photons-flux)).

## Check your work

**The image must not change.** A guide changes the noise, never what the image converges to.
Render the same scene for a long time with your guide and with the tutorial's unguided
emission, and compare the mean brightness of each caustic, as in the tutorial's check.

**The guide must learn.** Count the photons each pass stores. The count rises over the first
passes. `example_guided` fails unless its last pass stores more than twice as many as its first.

| What you see | Likely cause |
|---|---|
| A caustic is too bright or too dark by a constant factor | The flux lacks `a.power_scale` or the division by `l.density`, or n is not the number of photons emitted |
| Part of a caustic is missing | The caster reaches outside its bounding sphere, or the pair's prior is 0 |
| A caustic is too bright where two casters lie close together | The first-hit test is missing |
| The number of stored photons does not rise | The lookups do not credit, the record lacks the cell, or `update` is not called |
| A caster-free guide does not improve | `l.u_dir` does not set the photon's direction |

## Details

The [API reference](../reference/api.md) lists every field and call. The rules below are the
ones that decide whether your code is correct.

- **Grid size.** A pair's grid has `tile_res` × `tile_res` cells. `tile_res` is the last
  argument of `pairs` and of `caster_free`, and its default is 16. A cell learns only from the
  photons that pass through it. With `desc.n_photons` set, the library therefore shrinks the
  grids until all cells together number at most a quarter of the photons in a pass [CK20 §4.3].
- **Credits.** Only the ratios between credits matter. The library sums them in fixed point, so
  a credit below 2⁻³³ is lost and a cell's sum over a pass stops at 2³². If your amounts fall
  outside that range, multiply all of them by one constant.
- **Channels.** Lookups of photons on surfaces and of volume photons credit
  `csk::guide::Channel::Surface`. Lookups of photon beams credit `csk::guide::Channel::Beam`
  ([Volumes](volumes.md)).
- **Credits from a pick.** With `csk::pick`, credit the cell of the picked photon. The method
  itself credits every photon whose own radius reaches the lookup point [CK20 §6.1], which the
  last argument of `csk::pick` offers at a higher cost.
- **A radius from the cone.** The method gives each photon a radius that follows from how many
  photons share its cone [CK20 §4.3]. The radius of a pairs photon is
  `(a.cone_radius + a.cone_spread * d) / √n` for a pass of n photons, where d is the total
  length of its path so far, from the light through every bounce. A caster-free photon has no
  `Aim`. Its spread is 1 / √(π × `l.density` × your pdf of the direction), and from an infinite
  light its radius is 1 / √(π × `l.density` × your pdf of the point), both divided by √n in the
  same way. Store the radius with the deposit, as in `block.push({x, radius}, record)`, and
  build with `csk::Radius::deposited()` ([Choosing a radius](radius.md)).
- **Changing scenes.** The guide stays valid when the camera moves. `guide.reset()` returns it
  to the priors, and your pass count for `update` then starts again at 1. Build the guide again
  when a light or a caster is added, or when a caster leaves its bounding sphere
  ([Interactive rendering](interactive.md)).
- **GPU.** A guide on a GPU device takes the same calls ([GPU rendering](gpu.md)).
