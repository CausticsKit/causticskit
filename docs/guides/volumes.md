# Volumes

This guide shows how to render caustics in fog, smoke and other participating media. You need it
when light reaches a medium through glass or by way of a mirror, and your path tracer renders
that light as noise. It assumes you have finished the [tutorial](../tutorials/path-tracer.md).

## The idea: photons in the air

A *participating medium* is a volume that scatters light on its way through, such as fog or
smoke. Put the tutorial's glass ball in fog, and the light that the ball focuses shows in the
air as a bright cone before it reaches the floor. This is a *volume caustic*.

A path tracer renders fog by choosing points on each camera ray inside the medium and sending a
shadow ray from each one to the light. The glass ball defeats those shadow rays as it does on
the floor, because the light arrives along a bent path. Only a camera path that scatters in the
fog in a random direction, crosses the ball and happens to hit the light finds the caustic.

Photons find it without luck, as on surfaces. The two steps of photon mapping stay, with one
change to each.

- **Storing.** A photon in fog does not land. It flies through the medium and can collide at
  any point of its flight, so you decide what to store.
- **Looking up.** A camera ray in fog does not see one point. Every point of the ray inside the
  medium scatters some light toward the camera, so the lookup covers a segment of the ray.

Two numbers describe the medium on this page. The *extinction coefficient* σ_t is how often
light collides with the medium per unit of length. The *scattering coefficient* σ_s is how
often a collision scatters it on. The other collisions absorb it.

## Two ways to store the light

**Volume photons.** Store a point where the photon collides with the medium. A *volume photon*
is the tutorial's photon, in the air and not on a surface. The literature also calls it a
photon point. To look volume photons up, you might step along the camera ray and gather the
photons in a small ball at each step. That costs one lookup per step, and the step length is
one more number to tune. `csk::gather_ray` instead finds every photon near a whole segment of
the ray in one lookup. This is the *beam radiance estimate* of Jarosz, Zwicker and Jensen
(2008) [Jar08]. The "beam" in that name is the camera ray.

**Photon beams.** Store the whole straight segment that the photon flew through the medium. The
photon lit every point of that segment, not only the point where it collided. A camera ray then
gathers the *photon beams* that pass close to it. The method is from Jarosz, Nowrouzezahrai,
Sadeghi and Jensen (2011) [Jar11].

![Volume photons are points near the camera ray, and photon beams are segments that cross
it](../images/volumes.svg)

| | Volume photons | Photon beams |
|---|---|---|
| Store and map | `csk::PhotonDeposits`, `csk::PhotonMap` | `csk::BeamDeposits`, `csk::BeamMap` |
| Lookup | `csk::gather_ray` | `csk::BeamMap::gather` |
| Who sets the radius | The build, from a `csk::Radius` | You, for each beam |
| The record's flux | The photon's flux divided by a density | The photon's flux |
| Extra dependency | None | Embree 4 |

Start with volume photons. They reuse the store, the map and the build of the tutorial. Choose
photon beams when volume photons need too many photons for a smooth image. A beam covers a
whole segment where a volume photon covers one point, so the same photons fill the medium more
densely [Jar11 §1.1]. Each representation has a store and a map of its own, apart from the surface
photons.

## Volume photons, step by step

The code is from [`examples/fog.cpp`](../../examples/fog.cpp). Its scene is the quickstart's
point light under a tilted mirror. Fog fills the space below the height `top`, and the camera
looks straight down through it.

### 1. Store a photon where it collides

```cpp
s.walk(scene::Scene::uniform_sphere(u1, u2),
       csk::Vec3f(s.power() / static_cast<float>(n)),
       [&](csk::Vec3f x, csk::Vec3f wi, csk::Vec3f flux) {
           // Back from the floor to the fog's top, then the first collision at a
           // distance of pdf sigma_t exp(-sigma_t d). A record holds Phi / sigma_t.
           float const d = -std::log(1.0f - u3) / sigma_t, len = top / wi.z;
           if (d < len)
               block.push({x + wi * (len - d)}, {wi, flux / sigma_t});
       });
```

`s.walk` follows one photon and calls the lambda if the mirror reflects it toward the floor
point `x`. The direction `wi` points back along the photon's flight. The lambda adds the fog,
which the scene's walk does not know. The photon enters the fog a distance `len` before the
floor, and `d` is the distance to its first collision, sampled as a path tracer samples it. A
collision before the floor stores the photon.

In your renderer, the photon tracer already samples a collision when a photon crosses a medium.
Add the `push` there, into a `csk::PhotonDeposits` that holds volume photons only. The record
is a `csk::RgbPhoton`, with its direction pointing back along the photon's flight, as on a
surface.

### 2. Divide the flux by the deposit density

On a surface, a record holds the photon's flux. In a medium, it holds the flux divided by a
number c, the *deposit density* of your photon tracer. The density is how many photons the
tracer stores per unit of length that a photon flies.

The record needs the division because the medium decides how many photons you store. A photon
that flies a short length dx through the fog collides with probability σ_t dx. Thick fog
therefore stores many photons per metre and thin fog stores few, for the same light. The stored
photons measure the light multiplied by σ_t. The estimate needs the light itself, so each
record divides σ_t out. In `fog.cpp` this is the `flux / sigma_t` of the `push`.

| Your photon tracer stores a photon | c |
|---|---|
| at its first collision, whether the medium scatters or absorbs it there, as `fog.cpp` does | σ_t |
| at its first collision, and only if the medium scatters it there | σ_s |

A record that holds the flux itself gives an image that is wrong by the factor c. Nothing
crashes and the image looks plausible, so check this first when the brightness is off.

### 3. Build the map and gather along the camera ray

```cpp
csk::PhotonMap map(dev);
if (!map.build(deposits, csk::Radius::knn(32))) // radii from the 32 nearest [Jar08 4]
    return util::fail(dev);

auto const view = map.view<csk::RgbPhoton>();
csk::HgMedium const fog{csk::Vec3f(sigma_s), csk::Vec3f(sigma_t), g};
std::vector<csk::Vec3f> img(scene::kPixels);
for (uint32_t i = 0; i < scene::kPixels; ++i) {
    // Down from the fog's top: above it the air is clear.
    csk::RayQuery const q{
        s.pixel(i) + csk::Vec3f{0.0f, 0.0f, top}, {0.0f, 0.0f, -1.0f}, 0.0f, top};
    csk::gather_ray(view, q, csk::Kernel::Biweight, [&](uint32_t j, float t, float w) {
        img[i] = img[i] + fog(view[j], t, q) * w;
    });
}
```

The build is the tutorial's, and the section on radii below lists the choices. A
`csk::RayQuery` is a segment of a ray. Its first four members are the ray's origin, its
direction of unit length, and the distances `t0` and `t1` where the segment starts and ends.
Give it the part of a camera ray that lies inside the medium, up to the next surface.

`csk::gather_ray` treats each photon as a disc that has the photon's radius and faces the ray.
It calls the lambda for each photon whose disc the segment crosses, with the photon's index
`j`, its place `t` along the ray and its weight `w`. The weight already contains the division
by the disc's area. `csk::Kernel::Biweight` is the smooth kernel of Jarosz and colleagues
[Jar08 eq. 22], and the other kernels work too.

### 4. Multiply by the medium

`fog` computes what each photon adds besides its weight. It is a `csk::HgMedium`, a ready-made
function object for a *homogeneous* medium, one that is the same everywhere, with a
Henyey-Greenstein phase function of asymmetry `g`. For one photon, `fog(view[j], t, q)` returns

```
record's flux × σ_s × exp(−σ_t × (t − t0)) × phase(photon's direction, direction to the camera)
```

The exponential is the camera ray's *transmittance* from the start of the segment to the
photon, which is the fraction of light that crosses that stretch without a collision.

Two factors remain your renderer's job, because they belong to the camera path. The first is
the path's throughput at the origin of the ray. The second is the camera ray's transmittance
from its origin to `t0`, for a ray that crosses some of the medium before the segment starts.
In `fog.cpp` both are 1, because the air above the fog is clear. In a path tracer, they are the
`beta` and `transmittance_to_t0` below.

```cpp
csk::RayQuery const q{o, d, t0, t1};
csk::Vec3f sum{};
csk::gather_ray(view, q, csk::Kernel::Biweight, [&](uint32_t j, float t, float w) {
    sum = sum + medium(view[j], t, q) * w;
});
L = L + beta * transmittance_to_t0 * sum;
```

## Photon beams, step by step

No example covers beams, so this code is a sketch with your renderer's names. Beams need a
library built with `CAUSTICSKIT_ENABLE_BEAMS`, which is on by default and requires Embree 4
([Installing](../getting-started/install.md)).

### 1. Store each segment

```cpp
csk::BeamDeposits<csk::RgbBeam> beams(dev);
auto block = beams.block(b); // one block per parallel task, as with photons

csk::beam::Header beam;
beam.p0 = p0;                 // where the segment starts
beam.p1 = p1;                 // where it ends
beam.radius = radius;         // the beam's radius at p0
beam.cone_slope = cone_slope; // how much the radius grows per unit of length
block.push(beam, {flux, sigma_t}); // the record, a csk::RgbBeam
```

Push one beam for each straight segment that a photon flies through the medium.

- **`radius`** is how far from the beam's axis a camera ray can pass and still see the beam.
  You choose it, as you choose a photon's radius. A `cone_slope` of 0 keeps it constant.
- **`flux`** is the photon's flux at `p0`, with no division by a deposit density.
- **`sigma_t`** is the extinction that dims the beam along its length. It depends on where you
  end the beam.

| The beam | `p1` | The record's `sigma_t` |
|---|---|---|
| A long beam runs to the next surface, wherever the photon collides | The surface point | The medium's σ_t |
| A short beam ends where the photon collides, or at the surface if the photon gets there | That point | 0 |

A long beam carries light past the points where the photon might have collided, so the lookup
must dim it by the transmittance. A short beam already reaches a given length only as often as
the transmittance says, so dimming it again would count the medium twice. Both ends of a beam
must be finite. Use a short beam where the photon's ray meets no surface. Křivánek and
co-authors name and analyse the two kinds [KGH14 §4.2, §5.1.1].

### 2. Build the map and gather along the camera ray

```cpp
csk::BeamMap beam_map(dev);
if (!beam_map.build(beams)) // no radius: every beam brings its own
    return report(dev);     // your error handling, as for a photon map
auto const view = beam_map.view<csk::RgbBeam>();
csk::HgMedium const medium{sigma_s, sigma_t, g}; // each coefficient a csk::Vec3f

csk::beam::Query q;
q.origin = o;
q.dir = d;        // unit length
q.t_near = t0;    // the part of the camera ray inside the medium
q.t_far = t1;
q.u_width = 1.0f; // each beam keeps its own radius

csk::Vec3f sum{};
beam_map.gather(q, [&](uint32_t i, csk::beam::Hit const& h, float kt) {
    sum = sum + medium(view[i], h, q) * kt;
});
L = L + beta * transmittance_to_t_near * sum;
```

`gather` calls the lambda for every beam that passes within its radius of the camera ray's
segment, which the library calls a *window*. The lambda receives the beam's index `i`, the
geometry of the meeting in `h`, and a time weight `kt`, which is 1 unless you render
[motion blur](motion-blur.md). For a beam, `medium(view[i], h, q)` returns

```
flux × σ_s × transmittance along the beam × transmittance along the camera ray
     × phase × h.k / h.sin_theta
```

- The transmittance along the beam covers the length `h.s` from `p0`, with the record's
  `sigma_t`.
- The transmittance along the camera ray covers the length `h.d_cam` from `t_near`, with the
  medium's σ_t.
- `h.k` is the kernel across the beam, 1 / (2 × radius), and `h.sin_theta` is the sine of the
  angle between the beam and the camera ray [Jar11 §7.3, eq. 38].

Your renderer's two factors are those of volume photons, with `t_near` in place of `t0`.

## Count every path once

The tutorial's rule holds in a medium too. Each light path has exactly one owner.

- **Store only after a caster.** A *caster* is an object that creates caustics, here a
  specular surface. Light that reaches the fog straight from the light is direct light, which
  your shadow rays from the fog already render.
- **End the photon at its first collision** in the medium [CK20 §7.2]. A camera path that
  scatters in the fog gathers along its later segments too, so camera paths already find the
  light that scatters more than once. A photon stored after a second collision would count
  that light twice.
- **Gather on every camera segment** that crosses the medium, from the ray's origin to the next
  surface, whether or not the camera path scatters on the way.
- **Drop the emission that photons own.** A camera path that has scattered in the medium and
  then reaches the light through casters alone does not add the light's emission. The scatter
  takes the place of the matte surface in the table of the tutorial's step 4.

## Radii in a medium

The choices of [Choosing a radius](radius.md) apply, with one new argument. A progressive
radius shrinks the size of the kernel by a fixed schedule. That size is a length, an area or a
volume, and the fourth argument of both functions below, `dims`, states which. Its default is 2.

| What the radius belongs to | The kernel | `dims` |
|---|---|---|
| A volume photon, for `csk::gather_ray` | A disc that faces the camera ray | 2 |
| A photon beam | An interval across the beam | 1 |
| A volume photon, for `csk::gather` at a point inside the medium | A ball | 3 |

```cpp
map.build(deposits, csk::Radius::global(r0, 2.0f / 3.0f, pass)); // volume photons [PPB11 §4]
beam.radius = csk::radius::global(r0, 2.0f / 3.0f, pass, 1);   // beams [PPB11 eqs. 16, 17]
```

The two names differ only in the case of one letter. `csk::Radius::global` makes a policy for a
photon map's build, with `dims` 2 or 3. `csk::radius::global` returns the radius of a pass as a
`float`, for any of the three.

The third row serves methods that look photons up at points inside a medium
([Unified points, beams and paths](upbp.md)). There, multiply the weight of
`csk::Kernel::Uniform` by 3 / (4r), because the library's kernels divide by a disc's area.

## Check your work

`build/bin/example_fog` prints the number of photons it stored and writes `fog.pfm`, a soft
bright patch where the mirror's light crosses the fog.

In your renderer, render the scene for a long time with photons and by path tracing alone, with
a large light so that path tracing converges. The mean of the two images must agree within
noise, over the whole image and over the region of the volume caustic. Two more comparisons
need no path tracer. Volume photons and photon beams must agree with each other in the same
way. So must volume photons stored at the first collision whatever happens there, with
c = σ_t, and volume photons stored only if the medium scatters them there, with c = σ_s.

| What you see | Likely cause |
|---|---|
| The volume caustic is wrong by a constant factor that changes with the fog's density | The record holds the flux and not the flux divided by c, or c is the wrong coefficient |
| It is too bright behind fog that the segment does not cover | The camera ray's transmittance from its origin to `t0` or `t_near` is missing |
| With `g` not 0, light that should scatter forward scatters backward | A volume photon's direction points along the photon's flight and not back along it |
| Short beams fade too fast along their length | Their record holds the medium's σ_t and not 0 |
| A few photons are missing, and the image changes with the compiler's flags | You compile the code that calls `gather_ray` with fast math |

## Details

[Conventions](../reference/conventions.md#volume-photons) has the exact rules for
`csk::RayQuery` and `csk::gather_ray`, including how a segment limits each photon's radius and
which compiler flags `gather_ray` forbids. The [API reference](../reference/api.md) lists every
member and default.

**Segments and windows.** A `csk::RayQuery` is half-open, `t0` ≤ t < `t1`, so consecutive
segments of a ray count each volume photon once. A `csk::beam::Query` is closed, `t_near` ≤ t ≤
`t_far`, so a beam that meets the ray exactly at the shared end of two windows counts in both.

**A beam's radius.** At a distance s from `p0`, the radius is the larger of `radius` +
`cone_slope` × s and the pixel's footprint. The first describes a photon whose footprint grows as
it flies [CK20 §4.3]. The second keeps a beam from being narrower than a pixel where the camera
sees it [CK20 §6.2.1]. The footprint is off unless you set `csk::BeamMapDesc::pixel_footprint` to
`{{eye.x, eye.y, eye.z}, pixel_angle, 0}`, or for an orthographic camera to
`{{}, 0, pixel_width}`, and pass the desc to the map's constructor. A lookup can also draw its
radius between the pixel's and the beam's own. `beam::Query::u_width` is the uniform random number
for that draw, one for all the beams of a query. The pixel's radius is `beam::Query::w_pixel` if
you set it above 0, and otherwise the map's footprint. With a `u_width` of 1, or without a pixel
radius, each beam keeps its own.

**Beams at a point.** `beam_map.gather(csk::Query{x}, visit)` calls `visit(i, h, kt)` for every
beam whose radius reaches the point `x`, with `h` a `csk::beam::PointHit` [Jar11 §6.2, eq. 24].
The radiance scattered at `x` is the sum of flux × σ_s × transmittance along the beam over the
length `h.s` × phase × `h.k` × `kt`. `csk::HgMedium` has no form for a point.

**Media that are not grey.** A *grey* medium has the same coefficients in every colour channel.
In any other medium, a photon tracer usually samples collisions with the coefficients of one
channel. The deposit density c is then that channel's coefficient, a single number. The
photon's flux must hold, for each channel, the ratio of that channel's transmittance to the
sampled channel's, as the tracer's throughput does. A short beam's `sigma_t` is the medium's
σ_t minus the sampled channel's σ_t, channel by channel [Nov18 §5.2.2].

**Other media.** For a medium that is not homogeneous, or for another phase function, replace
`csk::HgMedium` with your own function. For volume photons, it uses σ_s at the point
`q.o + q.d * t` and your own transmittance along the camera ray [Jar08 eq. 21]. For beams, the
transmittance along a long beam must be an unbiased estimate [PPB11 §5.2]. A grey medium can
avoid it. End every beam at the photon's first real collision or at the surface, and use no
transmittance along the beam.

**Sharing light with path tracing.** The weights of [Glossy caustics with MIS](mis.md) cover
photon beams and not volume photons. Weigh each beam by
`csk::mis::photon_weight(pdf, view[i].light_pdf)`, where `pdf` is the phase function's density
for the direction `-h.dir`, toward the beam's start.

**Feedback for a guide.** With [guided emission](guiding.md), a lookup credits the cell in the
record's `guide` member. Volume photons credit `csk::guide::Channel::Surface`, and photon beams
credit `csk::guide::Channel::Beam`.

**Path length.** A fixed bounce limit applies as on surfaces
([Conventions](../reference/conventions.md#path-length)). `gather_ray` takes the candidate test
as its fifth argument. `csk::BeamMap::gather` has none, so store the bounce count in
`csk::beam::Header::host_bits`, and let your lambda skip a beam whose
`view.headers[i].host_bits` is too large.

**Sums that do not depend on order.** `csk::BeamMap::gather` visits beams in no fixed order,
and a sum of floats depends on the order. A `csk::FixedSum<3>` adds in fixed point, with
`sum.add(channel, value)` and `sum.value(channel)`, and gives the same bits in any order. It
rounds each term to a multiple of 2⁻³² and stops growing at 2³², so scale your terms.

**On a GPU.** [GPU rendering](gpu.md) teaches the stores, the builds and the lookups on a GPU.
The [GPU reference](../reference/gpu.md) has what a medium adds. `map.find_pairs` with
`csk::GpuRayQueries` replaces `gather_ray`, and beams have a store, a map and programs of their
own.

Bracketed keys refer to the [references](../reference/references.md).
