# Glossy caustics with MIS

This guide shows how to render caustics from casters that are glossy, such as brushed metal or
frosted glass. Photons and path tracing can both render such a caustic. You will share the light
between them with two weights, so that every path is still counted once. The guide assumes you
have finished the [tutorial](../tutorials/path-tracer.md), and it replaces one rule of the
tutorial's step 4.

The method is the approximate multiple importance sampling (MIS) of Conty Estevez and Kulla
(2020) [CK20 §7.1], which the [references](../reference/references.md) list. The library's part
is a few small functions in the namespace `csk::mis`.

## Why a hard split fails for rough reflectors

The tutorial calls every specular surface a caster and every matte surface a receiver. A path
from a receiver through a caster to the light then belongs to the photons, and the path tracer
must not add it. For a perfect mirror this split costs almost nothing, because the path tracer
finds such a path only by a lucky bounce.

A *glossy* surface reflects or refracts light into a narrow lobe of directions. The tutorial
counts it as matte, and so as a receiver, but neither side of the split suits it.

- **As a receiver**, it leaves the light it reflects to the path tracer. For a nearly smooth
  metal under a small lamp, a camera path must bounce off the floor onto the small part of the
  metal that reflects the lamp. The caustic is a scatter of bright pixels again.
- **As a caster**, it leaves that light to the photons. For a rough metal under a large lamp,
  the light is a soft glow over a wide area, where photons are sparse and each lookup blurs
  them. A shadow ray from the metal would have found the lamp at once.

The better method changes gradually with the roughness of the caster and the size of the light.

## The idea: two weights share each path

Multiple importance sampling lets both methods render the same path. Each method multiplies its
result by a weight, and the two weights of a path add up to one. The path is then counted once
in total, and the method that finds it more readily receives the larger weight.

The path runs from a receiver through one or more casters to the light. The path tracer
multiplies the light it reaches along such a path by the weight W_l. The photon lookup at the
receiver multiplies each photon by the weight W_p. Both weights come from three numbers.

- **pb** is the probability density with which the path tracer leaves the receiver toward the
  caster. It is the pdf of your BSDF sampling at the receiver, which for a matte receiver is the
  cosine divided by π.
- **pl** measures how concentrated the light is between the light and the caster next to it. It
  is the smaller of two pdfs at that caster, both for the direction to the light. One is the pdf
  of your light sampling, per unit of solid angle, as for a shadow ray. The other is the pdf of
  the caster's BSDF sampling.
- **np** is the number of photons that one lookup stands for, 16 by default.

```
W_l = pb / (pb + np × pl)          the path tracer's weight
W_p = np × pl / (pb + np × pl)     the photons' weight
```

The weights are a contest between pb and np × pl [CK20 eqs. 8-9]. A small lamp seen in a smooth
caster gives a large pl. That caustic is sharp, the path tracer rarely finds it, and W_p is
close to one. A large light or a rough caster gives a small pl, and W_l grows. Through a perfect
mirror under a point light, pl is infinite and W_p is exactly one, which is the tutorial's
split.

The weights add up to one only if both sides use the same pb and the same pl for a path. The
steps below show where each side gets them.

## How to do it

### Step 1: tag the casters

Specular no longer means caster, so the decision needs a tag of its own, for example a flag on
the material. The photon tracer bounces a photon at a tagged surface. At any other surface it
stores the photon, if the photon has met a caster before, and stops. Camera paths look photons
up at the surfaces without the tag, which are the receivers.

### Step 2: store pl with each photon

```cpp
// At the first caster the photon hits, point p. The photon left the light at photon_origin.
float light_pdf = light.pdf(p, photon_origin);                 // your light sampling's pdf
light_pdf = csk::mis::pl(light_pdf, caster_pdf, caster_delta); // the smaller of the two
// ... the photon bounces on, and at the receiver:
block.push({x}, {-d, flux, guide_id, light_pdf});
```

- **`light.pdf(p, photon_origin)`** stands for your own function. It is the pdf with which a
  shadow ray from `p` would choose the point `photon_origin` on the light, per unit of solid
  angle.
- **`caster_pdf`** is the pdf of the caster's BSDF sampling at `p`, as a camera path would meet
  it. The camera path arrives along the direction in which the photon leaves `p`, and it samples
  the direction toward the light.
- **`caster_delta`** is true for a perfectly specular bounce, which keeps the light's pdf.

Later casters change nothing. The first caster on the photon's path is the last vertex of a
camera path before the light, so both sides can compute the same pl there. `light_pdf` is the
fourth field of `csk::RgbPhoton`. The third is the cell of [guided emission](guiding.md), or
`csk::kNone` without a guide.

### Step 3: weigh each photon at the lookup

```cpp
csk::Picked const k = csk::pick(view, {x, u, footprint, time}, csk::Kernel::Uniform,
                                csk::FluxLuminance<csk::RgbPhoton>{view, lum});
if (k) {
    csk::RgbPhoton const& ph = view[k.index];
    float const pb = bsdf.pdf(wo, ph.dir); // sampling ph.dir at x
    float const w_p = csk::mis::photon_weight(pb, ph.light_pdf);
    L = L + beta * ph.flux * k.scale * bsdf.f(wo, ph.dir) * w_p;
}
```

`csk::mis::photon_weight` is the new part. Its `pb` is your BSDF's pdf of sampling the photon's
direction at the lookup point, and its pl comes out of the record.

The snippet uses `csk::pick` where the tutorial used `csk::gather`, as the method does
[CK20 §6.1]. A pick chooses one photon at random among those a gather would visit, and the
photon's flux times `k.scale` stands in for the gather's sum.

- **`{x, u, footprint, time}`** is the query. `u` is a uniform random number. `footprint` is the
  radius of the pixel's footprint at `x`, which clips every photon's radius
  ([Choosing a radius](radius.md)). `time` is -1 without motion blur.
- **`lum`** is a `csk::Luminance` with the luminance weights of your colour space. The pick
  favours photons whose flux has a high luminance.

With a gather, multiply each photon's term by its own `photon_weight` inside the lambda.

### Step 4: track the chain on each camera path

When a camera path reaches a light, the path tracer needs the pb of a receiver several bounces
back, and it must know whether the photons hold this path too. A `csk::mis::Chain` carries both
along the path. It holds pb, the number of casters crossed since the receiver, and whether the
latest vertex is a caster.

| Call | When | What it does |
|---|---|---|
| `chain = csk::mis::receiver(pdf, has_nondelta, is_delta)` | After you sample the BSDF at a surface that is not a caster | Starts a new chain with pb = `pdf`, or ends the chain if the sample cannot start one |
| `chain = csk::mis::through(chain)` | When the path arrives at a caster | Counts one more caster, if a chain has started |
| `csk::mis::lit(chain, max_bounces)` | When the path reaches a light | Returns true if the photons hold this path too |

`has_nondelta` says whether the surface has any lobe that is not perfectly specular, and
`is_delta` whether this sample came from a perfectly specular lobe. A chain starts only when the
first is true and the second is false.

`lit` is true when the chain has crossed at least one caster and fewer than `max_bounces`. Pass
the bound of your photon tracer's loop. A loop written as in the tutorial,
`for (int bounce = 0; bounce < kMaxBounces; ++bounce)`, stores photons that crossed fewer than
`kMaxBounces` casters, which is what `lit` tests.

### Step 5: weigh the lights the path tracer reaches

```cpp
float const w_l = csk::mis::lit(chain, max_bounces)
    ? csk::mis::light_weight(chain.pb, csk::mis::pl(light_pdf, bsdf_pdf, bsdf_delta))
    : 1.0f;
```

`light_pdf`, `bsdf_pdf` and `bsdf_delta` are the numbers of step 2, seen from the camera's side
at the last vertex before the light. Multiply the light's contribution by `w_l` in two places.

| The light is reached by | Multiply by `w_l`? |
|---|---|
| A ray from BSDF sampling that hits the light | Yes |
| A shadow ray from a caster | Yes, after `through` has counted that caster |
| A shadow ray from a receiver | No. That is direct light, which the photons never hold |

`w_l` multiplies on top of the weight with which your path tracer already combines shadow rays
and BSDF sampling. It replaces the third row of the table in the tutorial's step 4. That row
dropped the emission of a light reached from a matte surface through glass, and now you add the
emission, times `w_l`.

In a pass without a photon map, for example after a failed build, use 1 for `w_l`. The path
tracer alone then still renders a correct image.

## Check your work

The combined render must converge to the image that path tracing alone converges to. Two scenes
check it.

**A glossy caster under an area light.** Render the caustic for a long time with the weights,
and again by path tracing alone. Compare the means of the two images and of their regions, as in
the tutorial's check.

**An invisible sphere.** Place a glass sphere with an index of refraction of 1 between the light
and a receiver, and tag it as a caster. The sphere bends nothing, so the image must equal a path
traced image of the scene without the sphere. With the sphere in place, it blocks the shadow
rays from the part of the receiver behind it. The light there arrives only by camera paths that
cross the sphere, weighted W_l, and by photons, weighted W_p. The two images agree only if the
weights add up to one.

**Both sides must carry a share.** Either check is blind when one side carries nearly all of the
light, because a wrong weight on the other side then changes almost nothing. Add the photons'
contributions into a second image, and compare its sum with the sum of the whole caustic. The
library's own checks require the photons' share to lie between 20% and 80%. A large light close
to the caster lowers the share. With np = 16, path tracing carries at least a fifth of a path
wherever pl is at most a quarter of pb.

| What you see | Likely cause |
|---|---|
| The caustic is too bright, by up to a factor of two | One side lacks its weight |
| The caustic is too dark | The tutorial's rule still drops the path tracer's part, or `max_bounces` exceeds the bound of the photon tracer's loop |
| The photons add nothing | `light_pdf` was never stored. Its default of 0 gives W_p = 0 |
| A receiver seen from another receiver through a caster is too dark | `w_l` is applied to a shadow ray from a receiver |
| The error changes with the caster's roughness | The two sides compute pb or pl differently. Check that `caster_pdf` is the camera's pdf, at the photon's first caster |

## Details

The [API reference](../reference/api.md) lists the functions of `csk::mis`. The rules below are
the ones that decide whether your code is correct.

- **The method is approximate.** It compares two pdfs of each path and not the full pdfs of both
  methods [CK20 §7.1]. The image is still correct, because the two weights of a path add up to
  one. For the same reason any np is correct, as long as both weights use the same value.
  `light_weight` and `photon_weight` take np as an optional third argument.
- **Point lights.** No random ray hits a point light or a directional light [GeoTR §5.3]. Its
  light-sampling pdf is a delta function, which these weights take as infinite. Pass
  `std::numeric_limits<float>::infinity()` as `light_pdf`. Through a rough caster, pl is then
  the caster's pdf. Through a perfectly specular caster, pl stays infinite and the photons
  render the whole caustic.
- **Paths you do not weigh.** If the photons hold a kind of path at full weight, without W_p,
  the path tracer must drop that path, as in the tutorial [Jen01c §2.4.3]. A path that the
  photons hold and that the path tracer neither weighs nor drops is counted twice.
- **Guided emission.** With a [guide](guiding.md), credit the cell of the picked photon,
  `ph.guide`, with the luminance of its weighted contribution.
- **Media.** Inside a medium, the point where a camera path scatters plays the receiver's part.
  `csk::mis::scatter(phase_pdf)` starts a chain there, with the pdf of the phase function as pb.
  The weights then share the light between path tracing and the photon beams, and
  `csk::RgbBeam` has a `light_pdf` field for pl ([Volumes](volumes.md)). These weights do not
  cover volume photons. The method of Křivánek and others (2014) [KGH14] weighs paths, beams and
  volume photons together ([Unified points, beams and paths](upbp.md)).
- **A complete renderer.** The pbrt-v4 fork at
  [github.com/CausticsKit/pbrt-v4](https://github.com/CausticsKit/pbrt-v4) uses these weights in
  a full renderer.
