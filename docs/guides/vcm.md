# Vertex connection and merging

This guide shows how to build vertex connection and merging (VCM) on CausticsKit. It is for
readers who know the method from its paper, and for readers who are about to implement it. It
assumes the [tutorial](../tutorials/path-tracer.md), which introduces the store, the map and the
gather. The symbols are those of Georgiev's 2012 technical report, *Implementing Vertex
Connection and Merging* [GeoTR].

## The method in plain words

A bidirectional path tracer traces one subpath from a light and one from the camera. It then
joins a vertex of the first to a vertex of the second with a shadow ray. This join is a *vertex
connection*. Connections render most light well, but they almost never find a caustic that is
seen in a mirror or through glass. On such a path, both neighbours of the vertex on the
caustic's surface are specular, and a shadow ray cannot end on a specular vertex. Photon mapping
renders those paths well, but it is inefficient for the diffuse light that connections handle.

VCM, by Georgiev, Křivánek, Davidovič and Slusallek in 2012 [GKD12], uses both. It treats a
photon lookup as one more way to join two subpaths. A camera vertex is *merged* with every
light vertex within a radius r of it, as if the two were one vertex. A merge then has a
probability density, as a connection does. Multiple importance sampling (MIS) can therefore
weigh merges against connections, and each path is rendered mostly by the technique that
samples it best.

One pass has two stages [GeoTR §2.3]. The light stage traces the light subpaths, connects their
vertices to the camera, and stores the vertices for range search. The camera stage traces a
camera subpath through each pixel. It connects each camera vertex to a light and to the
vertices of one light subpath, and merges it with every stored light vertex within r. The
radius shrinks from pass to pass, so the image converges [GKD12 §6]. The papers call a pass an
iteration and a camera subpath an eye subpath.

The library is the range search. It stores the light vertices from all your threads, builds a
photon map over them in each pass, and finds the light vertices near each camera vertex. Both
subpaths, light tracing, the connections and every random number remain yours. So does every
MIS weight, with the report's special cases [GeoTR §5]. The library's `csk::mis` functions
belong to a different method ([Glossy caustics with MIS](mis.md)) and are not VCM's weights.

## Step 1: store the light vertices

A deposit is one light vertex. Its record is a struct of your own, which holds what a merge
needs.

```cpp
struct LightVertex {
    csk::Vec3f dir;          // where the subpath arrived from, pointing away from the surface
    csk::Vec3f flux;         // the subpath's throughput, as a flux
    float d_vcm, c_vc, c_vm; // the MIS quantities [GeoTR §6.1]
};
csk::PhotonDeposits<LightVertex> vertices(dev);

// In the light tracer, at a vertex y. wi points back along the arriving ray.
block.push({y}, {wi, flux, d_vcm, c_vc, c_vm});
```

- **Which vertices.** Store every light vertex on a surface with a non-specular lobe, from the
  first vertex after the light onward [GeoTR §2.3, §5.4]. Unlike the tutorial's photons, a
  vertex needs no specular bounce before it.
- **The flux** is the subpath's throughput divided by the number of light subpaths in the pass,
  which the report calls n_VM. This is the library's convention for any photon
  ([Conventions](../reference/conventions.md#a-photons-flux)).
- **The MIS quantities.** The report first defines d^VCM, d^VC and d^VM [GeoTR §4.1]. The last
  two depend on the radius. Store the radius-free pair c^VC and c^VM instead, and form d^VC and
  d^VM at the merge [GeoTR eqs. 62 and 63].
- **No BSDF** is stored. A merge evaluates the BSDF at the camera vertex.

## Step 2: build the map with one radius

The MIS weights of all techniques of one path must use the same radius [GeoTR §6.1]. A radius
from each vertex's neighbours breaks this rule, so do not build with `csk::Radius::knn()`. Give
every vertex of the pass the same radius.

```cpp
// Pass i counts from 1. GKD12's schedule, with alpha between 0 and 1 [GKD12 §6].
float const r_i = r_1 * std::sqrt(std::pow(static_cast<float>(i), alpha - 1.0f));

if (!map.build(vertices, csk::Radius::global(r_i, 1.0f, 0)))
    return report(dev); // your error handling
auto const view = map.view<LightVertex>();
```

Called with 1 and 0 as its last two arguments, `Radius::global` stores exactly the radius you
pass, so any schedule of your own works. Two other policies also keep one radius for a path.

- **`Radius::global(r_1, alpha, pass)`** follows the library's own schedule [KZ11], with `pass`
  counted from 0. Its radii are a few per cent larger than those of GKD12's schedule.
- **`Radius::per_query()`** takes the radius from the `Query::r` of each lookup. Use it when
  each camera subpath has a radius of its own, for example from its pixel's footprint
  [GeoTR §6.1].

## Step 3: merge at each camera vertex

At each camera vertex on a surface with a non-specular lobe, gather the light vertices within
the radius. Here `z` is the camera vertex at position `x`, `beta` is the camera subpath's
throughput there, and `bsdf` and `merge_weight` are your functions.

```cpp
csk::gather(view, csk::Query{x, 0.0f, r_i}, csk::Kernel::Uniform, [&](uint32_t j, float w) {
    LightVertex const& y = view[j];
    float const w_vm = merge_weight(z, y, eta_vcm);
    L = L + beta * bsdf(z, y.dir) * y.flux * (w * w_vm);
});
```

- **`bsdf(z, y.dir)`** is the BSDF at the camera vertex for light arriving from `y.dir`, without
  a cosine ([Conventions](../reference/conventions.md#the-bsdf-takes-no-cosine)).
- **`y.flux`** already contains the division by n_VM.
- **`w`** is the gather's weight. With `Kernel::Uniform` it is 1 / (π r²), the disc in the
  density of a merge [GeoTR eq. 10].
- **`w_vm`** is the MIS weight of the merge, from the quantities of both vertices
  [GeoTR §4.2]. It needs two reverse densities, and the BSDF at the camera vertex gives both
  [GeoTR §4.3].
- **`eta_vcm`** is the merge factor η_VCM. It is the area of the merge's disc times the ratio
  of the two sample counts, (n_VM / n_VC) π r² [GeoTR eq. 20]. Here n_VC is the number of light
  subpaths that each camera subpath connects to, usually 1.

## The single-stage variant

The report also describes a variant that needs less memory [GeoTR §6.2]. The camera subpaths of
a pass merge with the light vertices of the previous pass, and the map of the current pass is
built at the end. The light vertices of one pass are then used with two radii. Their
connections happen in the pass that traces them, and their merges happen in the next pass. The
map is built at the radius of the pass that traced its vertices, so give each merge the current
r_i in `Query::r`. Two rules keep the weights correct.

- Keep c^VC and c^VM on both subpaths, not d^VC and d^VM.
- Evaluate every weight of a pass with the η_VCM of that pass's merges. This includes the
  weights of the camera subpath's connections and of light tracing [GeoTR eq. 46].

The report does not state these rules. They follow from its requirement of one radius for all
techniques of a path.

## On a GPU

Your device code stores the light vertices in a GPU store, and the map is built on the device.
[GPU rendering](gpu.md) describes the three ways to look the map up, and all three serve
merges. With `csk::optix::gather`, build the map with `Radius::global` at r_i, or at a larger
radius that `Query::r` clips to r_i. OptiX visits the vertices in no fixed order, so add the
merges in a `csk::FixedSum` if you need the same sum every time. With `find_pairs`, your kernel
weighs each pair, which keeps the BSDF and the weight out of the search. On a GPU, a record's
alignment is at most 8 bytes.

## Check your work

Set η_VCM to 0 in every weight, skip the merges, and leave out d^VM, which eq. 63 divides by
η_VCM. The weights are then those of bidirectional path tracing [GeoTR §5.5], and the image
must agree with your path tracer's within noise.

Then turn the merges back on. The image must converge to the same result, because the blur of
the merges vanishes as the radius shrinks [GKD12 §6]. Compare the mean brightness of the whole
image and of regions within it.

## Details

The [API reference](../reference/api.md) has every signature. The bracketed keys are listed in
[References](../reference/references.md).

- **Vertices that are never merged.** The vertex on the light and the vertex on the camera are
  not stored [GeoTR §2.3]. A vertex on a surface with only specular lobes cannot be merged, on
  either subpath [GeoTR §5.4].
- **The radius test is strict.** A light vertex at distance d is merged when d² < r².
- **Your weights need the merge's radius.** `csk::radius::global(r_1, alpha, pass)` returns
  the radius that `Radius::global(r_1, alpha, pass)` stores. Over a map built with
  `Radius::per_query()`, a gather without a finite `Query::r` above 0 finds nothing.
- **A maximum path length.** Store each light vertex's length in `Deposit::host_bits`, as in
  `block.push({y, 0.0f, length}, vertex)` with a 16-bit `length`. Pass `csk::gather` a fifth
  argument, a function of the vertex's index that returns false for a merge that would be too
  long. It reads the length with `view.host_bits(j)`
  ([Conventions](../reference/conventions.md#path-length)).
- **The first pass of the single-stage variant** has no earlier map. The report traces an
  extra set of light subpaths for it, or skips its merges and doubles the merges of the second
  pass [GeoTR §6.2].
- **Parameters.** Georgiev and co-authors recommend α = 0.75 for VCM, and a smaller first
  radius than for progressive photon mapping [GKD12 §8].
