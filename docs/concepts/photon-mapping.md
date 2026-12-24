# Photon mapping in ten minutes

This page explains what photon mapping is and why a path tracer wants it. It assumes you have
written a path tracer, or know how one works, and it contains no library code. If you already
know photon mapping, skip to [How CausticsKit fits in your renderer](overview.md).

## The light a path tracer cannot find

A path tracer follows paths from the camera. Each time a path reaches a matte surface, the
renderer sends a shadow ray toward a light to ask how much light arrives there. This works
whenever light travels to the surface in a straight line.

Now put a glass ball between the light and the floor. The ball bends the light and focuses it
into a bright spot on the floor, called a *caustic*. A shadow ray from that spot toward the
light hits the ball, so the renderer concludes that the spot is in shadow. The light does
arrive, but along a bent path, and a shadow ray is a straight line.

The path tracer has one way left to find this light. The camera path must bounce off the floor
in a random direction, pass through the ball, and happen to hit the light. For a small light
this almost never happens. When it does, that one sample is far brighter than the pixel should
be. The image shows scattered bright pixels where the caustic should be.

| Path tracing alone, 200 samples per pixel | With a photon map, in the same time |
|:---:|:---:|
| ![A caustic made of scattered bright pixels](../images/caustic-alone.png) | ![The same caustic, smooth with a sharp edge](../images/caustic-photons.png) |

*The caustic under a glass ball, enlarged and darkened to show its shape. Both renders took
0.6 seconds on a laptop.*

## The idea: start from the light

The same path is easy to find from the other end. Every ray that leaves the light toward the
ball is bent onto the floor. No luck is needed.

Photon mapping therefore renders in two steps.

![Photons leave the light, pass through the glass and land on the floor. A camera ray then
collects the photons near the point it hits.](../images/two-passes.svg)

1. **Trace photons.** Send many small packets of light, called *photons*, from the lights into
   the scene. Follow each one through its reflections and refractions. Where a photon lands on
   a matte surface, record its position, the direction it came from and the power it carries.
   This set of records is the *photon map*.
2. **Look them up.** Trace camera paths as before. When a path reaches a matte surface, find
   the photons that landed near that point. Many photons nearby means the point is bright.

## From photons to brightness

Each photon carries a share of the light's power, called its *flux*. A light of power P that
emits n photons gives each photon P / n.

To estimate the light arriving at a point x, collect the photons within a radius r of x. The
sum of their flux is the power that landed on a disc of area π r². Power divided by area is
how brightly the disc is lit. The surface reflects part of that light toward the camera, and
the material's BSDF says how much. The radiance that leaves x toward the camera is therefore

```
radiance ≈ sum over the nearby photons of  BSDF(photon direction, camera direction) × flux / (π r²)
```

This sum is the whole of photon mapping. It is called a *density estimate*, because it measures
how densely power landed around x. The lookup is called a *gather*.

## The radius trades blur against noise

The radius r is the one number you have to choose, and it pulls in two directions.

- A large radius collects many photons, so the estimate is smooth. It also averages over a
  large disc, so sharp edges of the caustic are blurred.
- A small radius keeps edges sharp. It collects few photons, so the estimate is noisy.

*Progressive photon mapping* removes the compromise. It repeats both steps many times, each
time with new photons and a slightly smaller radius, and averages the results. Each repetition
is called a *pass*. The noise averages out and the blur shrinks with the radius, so the image
converges to the correct one.

| 1 pass | 8 passes | 512 passes |
|:---:|:---:|:---:|
| ![A noisy caustic](../images/caustic-1.png) | ![A cleaner caustic](../images/caustic-8.png) | ![A smooth caustic](../images/caustic-512.png) |

*The same caustic after 1, 8 and 512 passes. The noise averages out.*

[Choosing a radius](../guides/radius.md) explains the options. One of them needs no number from
you at all.

## Photons render only what path tracing cannot

A path tracer already renders most light well, so photons should replace only the paths that it
struggles with. The usual split gives the photon map the caustics and leaves everything else to
the path tracer.

![Three sketches: direct light and light seen through glass belong to the path tracer, and
light focused by glass onto a matte surface belongs to the photon map.](../images/paths.svg)

The split must be exact. If both sides render the same path, that light is counted twice and
the caustic is too bright. If neither does, it is missing. The
[tutorial](../tutorials/path-tracer.md) shows the few lines of code that enforce the split.

Other methods divide the paths differently. For example, stochastic progressive photon mapping
takes all indirect light from photons ([guide](../guides/sppm.md)).

## What is hard, and what CausticsKit does

The idea is simple. A fast implementation is not, and this is where the library helps.

| The hard part | What the library gives you |
|---|---|
| Storing millions of photons from many threads at once | A photon store that every thread can append to |
| Finding the photons near a point quickly | A search tree, built on all threads, and a fast lookup |
| Choosing the radius | A radius from each photon's neighbours, and the progressive schedule |
| Large scenes, where most photons land where the camera never looks | [Guided emission](../guides/guiding.md), which learns where photons are needed |
| Glossy surfaces, which both methods can render | [Weights](../guides/mis.md) that combine them |
| Running all of this on a GPU | The same maps and lookups in CUDA and OptiX |

You still write the photon tracer, which emits photons from your lights and bounces them through
your scene. It reuses the intersection and material code your path tracer already has. You also
write the few lines that add the gathered photons to a camera path.

## Where to go next

- [Quickstart](../getting-started/quickstart.md): run the smallest example.
- [Tutorial](../tutorials/path-tracer.md): add caustics to a path tracer.
- [Glossary](glossary.md): the terms above, and the rest that these pages use.

To read more about the method itself:

- Jensen, Christensen and Suykens, *A Practical Guide to Global Illumination Using Photon
  Mapping*, SIGGRAPH 2001 course notes. The standard introduction. The
  [2000 edition](https://graphics.stanford.edu/courses/cs348b-01/course8.pdf) is online. These
  pages cite the 2001 notes, as in [Jen01c §2.3.2]. The 2000 edition numbers the same sections
  and equations without the leading 2.
- Pharr, Jakob and Humphreys, *Physically Based Rendering*, third edition,
  [section 16.2](https://www.pbr-book.org/3ed-2018/Light_Transport_III_Bidirectional_Methods/Stochastic_Progressive_Photon_Mapping).
  Progressive photon mapping with a complete implementation.
- Knaus and Zwicker, *Progressive Photon Mapping: A Probabilistic Approach*, 2011. The radius
  schedule that the library's progressive mode uses.
