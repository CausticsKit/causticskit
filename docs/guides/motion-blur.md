# Motion blur

This guide shows how to render caustics in a scene where things move while the shutter is open.
You need it when your renderer gives each camera ray a time and something in view moves. It
assumes you have finished the [tutorial](../tutorials/path-tracer.md).

## The idea: photons that remember when they flew

A renderer with motion blur gives each camera path a time inside the *shutter interval*, the
span during which the shutter is open. It traces the path through the scene as it is at that
time, and a pixel averages many such paths. The first thing to try for photons is the same.
Trace each photon path at a random time, and store its photons as in the tutorial.

That photon map mixes all times. A lookup then returns the light at a point averaged over the
whole shutter, whatever the time of the camera path. The average is correct where the camera and
the surface it sees are still. The average is wrong where either one moves, because the point
that a pixel sees then changes with time, and so does the light there. Think of a camera that
follows a moving glass ball. The caustic stays in place in the image and should be sharp. The
mixed map smears it along the ball's travel.

The method of Cammarano and Jensen (2002) [CJ02] fixes the lookup. Each photon remembers the
time of its path. A lookup at camera time u weighs each photon by how close in time it is. A
photon traced near u counts, and a photon traced at another time does not. The weight is a
kernel in time, as the tutorial's kernel is a weight in space. Its half width h plays the role
of the radius. A small h blurs less in time, but each lookup then finds fewer photons, so the
image has more noise.

All times on this page are fractions of the shutter interval, from 0 when it opens to 1 when it
closes.

## The steps

The code is from [`examples/motion.cpp`](../../examples/motion.cpp). Its scene is the
quickstart's point light and tilted mirror. Both move a distance `travel` along x while the
shutter is open, and the camera follows them.

### 1. Make a timed store

```cpp
csk::DepositsDesc desc;
desc.timed = true;
csk::PhotonDeposits<csk::RgbPhoton> deposits(dev, desc);
```

A *timed* store keeps a `csk::PhotonTime` beside every deposit.

### 2. Give each photon path a time

```cpp
util::Rng rng(0, i);
float const t = rng.uniform(), u1 = rng.uniform(), u2 = rng.uniform();
scene::Scene at = s;
at.light.x += travel * (t - 0.5f);
at.centre.x += travel * (t - 0.5f);
// h = 0: every path meets what moves, so the build sets its width.
at.walk(scene::Scene::uniform_sphere(u1, u2),
        csk::Vec3f(s.power() / static_cast<float>(n)),
        [&](csk::Vec3f x, csk::Vec3f wi, csk::Vec3f flux) {
            block.push({x}, {wi, flux}, csk::PhotonTime{t, 0.0f});
        });
```

Draw one time `t` for each photon path, and trace the whole path through the scene as it is at
that time. Here `at` is the scene with the light and the mirror moved to their places at `t`.
The third argument of `push` is a `csk::PhotonTime{t, h}`. You choose between two values of `h`.

| The photon's path | Push `h` | What happens |
|---|---|---|
| met something that moves, a light included | below 1, such as 0 | The build sets the width |
| met nothing that moves | 1, the default | The photon counts fully at every camera time |

The second row keeps the caustics of the still parts of a scene as smooth as they are without
motion blur.

### 3. Build with nearest-neighbour radii

```cpp
csk::PhotonMap map(dev);
if (!map.build(deposits, csk::Radius::knn())) // timed: Knn only
    return util::fail(dev);
```

A timed store builds with `csk::Radius::knn` only. For each photon whose `h` is below 1, the
build finds the nearest photons in space and keeps those nearest in time [CJ02 §7.1]. They set
the photon's radius and its `h` together. With any other policy, the build returns false with
`CSK_ERROR_UNSUPPORTED` and leaves the store unchanged.

### 4. Give each lookup the camera path's time

```cpp
for (uint32_t i = 0; i < scene::kPixels; ++i)
    for (uint32_t j = 0; j < times; ++j) {
        float const u = (static_cast<float>(j) + 0.5f) / times;
        csk::Query q{s.pixel(i) + csk::Vec3f{travel * (u - 0.5f), 0.0f, 0.0f}};
        q.time = u;
        csk::gather(view, q, csk::Kernel::Cone, [&](uint32_t d, float w) {
            img[i] = img[i] + view[d].flux * (w * s.albedo / csk::pi<float> / times);
        });
    }
```

The example makes 8 lookups for each pixel, spread over the shutter. Each one moves the camera
to its place at time `u` and sets `q.time = u`. The weight `w` that the lambda receives then
already contains the kernel in time, so the rest of the lookup is the tutorial's. In your
renderer, each camera path already has a time. Set it in every `csk::Query` of that path.

A `time` below 0 is the default and means the lookup has no time. Every photon then counts
fully, as in an untimed map.

## Check your work

`build/bin/example_motion` prints the number of photons it stored and writes `motion.pfm`. The
camera follows the light and the mirror, so the exact image is the still caustic of
`build/bin/example_caustic_map`. Compare `motion.pfm` with `caustic_map.pfm`. The caustic is in
the same place and has the same mean brightness, with a softer edge. If you comment out
`q.time = u`, the caustic smears along x.

Three checks apply to your renderer.

- Render a still scene with a timed store and `h` = 1 for every photon. The image must equal,
  bit for bit, the image from an untimed store built with the same `csk::Radius::knn`.
- Let the camera follow a moving caster and its light. The caustic must stay sharp and in place.
- Compare a long render with path tracing alone, with motion blur and a large light. The means
  must agree within noise.

| What you see | Likely cause |
|---|---|
| A caustic that should be sharp smears along the motion | The lookup has no time, the photons have `h` = 1, or their `t` is not the time of their path |
| The build fails with `CSK_ERROR_UNSUPPORTED` | The radius policy is not `csk::Radius::knn` |

## Details

The [API reference](../reference/api.md) lists every member and default.

**Volumes.** `csk::RayQuery` and `csk::beam::Query` have a `time` member that works like
`csk::Query::time`. The same `desc.timed` makes a beam store timed, and its `push` takes the
`csk::PhotonTime` as a third argument. A beam map does not set `h`. It keeps the value you push
and treats a value outside (0, 1) as the whole shutter. To shrink a timed beam's radius and its
`h` over the passes, use `csk::radius::global(x0, alpha, pass, 2)` for each of them
[Mar19 eq. 18, §5]. The last argument is 2 where an untimed beam takes 1
([Volumes](volumes.md)).

**The kernel in time.** The kernel is a box of half width `h` around `t`, so a photon weighs
1 / (2h) inside it [CJ02 eq. 10]. The library folds the part of a box that passes an end of the
shutter back inside, so photons near the opening or the closing keep their full weight
[Sil86 §2.10].

**Your own loops.** `csk::gather`, `csk::pick` and `csk::gather_ray` multiply the kernel in
time into their weights, and a beam gather passes it to your visitor ([Volumes](volumes.md)). In
a loop of your own, or with `csk::gather_knn`, multiply each photon's weight by
`csk::time_kernel(view.times + i, u)`. The call needs a map with times, whose `view.times` is
not null.

**Without a timed store.** A renderer that works in passes can trace the photons and the camera
paths of one pass at one time, and draw a new time for each pass, as pbrt-v4 does
([Stochastic progressive photon mapping](sppm.md)). Its store needs no times.

**On a GPU.** The [GPU reference](../reference/gpu.md) has the rules for timed stores.

Bracketed keys refer to the [references](../reference/references.md).
