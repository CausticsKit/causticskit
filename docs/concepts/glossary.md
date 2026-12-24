# Glossary

The terms these pages use, in alphabetical order. Each entry says what the term means here and
links the page that explains it.

**Beam.** See *photon beam*.

**Block.** A numbered slot in a store that one thread fills at a time. Each parallel task takes
its own block, so threads rarely wait for each other.
([Threads, memory and errors](../guides/threads-memory-errors.md))

**BSDF.** The function that says how much light a surface scatters from one direction into
another. In a photon lookup it is used without the cosine factor.
([Conventions](../reference/conventions.md#the-bsdf-takes-no-cosine))

**Caster.** An object that creates caustics, such as a glass ball, a mirror or a water surface.
The surface on which the caustic appears is the *receiver*.

**Caustic.** Light that a specular object has focused onto another surface, or into a medium.
The bright curve inside a cup and the pattern on the floor of a swimming pool are caustics.
([Photon mapping in ten minutes](photon-mapping.md))

**Credit.** A lookup's report to a guide that one photon contributed a certain amount to the
image. The guide uses credits to send more photons the same way.
([Guided emission](../guides/guiding.md))

**Density estimate.** Estimating how much light arrives at a point from how many photons
landed near it. The core operation of photon mapping.

**Deposit.** One stored photon. It consists of a position, which the library reads, and a
*record*, which only your renderer reads.

**Device.** The object that owns the library's threads, memory budget and error state
(`csk::Device`). A GPU device also stands for one CUDA device.

**Flux.** The power a photon carries, in watts. A light's power divided among its photons.
([Conventions](../reference/conventions.md#a-photons-flux))

**Gather.** A lookup that visits every photon near a point (`csk::gather`). Compare *pick*.

**Glossy.** A surface that scatters light into a narrow lobe of directions, such as brushed
metal. It is neither specular nor fully diffuse. ([Glossy caustics with MIS](../guides/mis.md))

**Guide.** The object that learns which emission directions lead to useful photons and samples
new photons accordingly (`csk::Guide`). ([Guided emission](../guides/guiding.md))

**Host.** Your renderer. The library's header comments use this word for the program that
calls it.

**Kernel.** The function that weights photons by their distance from the lookup point.
`Uniform` counts all equally, and `Cone` and `Biweight` favour the nearest.
([Choosing a radius](../guides/radius.md))

**Lookup.** Any query of a photon map: *gather*, *pick*, `gather_knn` or `gather_ray`.

**Matte.** In these pages, any surface that is not perfectly specular. Matte surfaces receive
caustics. Also called diffuse, although a glossy surface counts as matte here.

**MIS.** Multiple importance sampling. A way to combine two methods that can render the same
light, by weighting each where it is better.
([Glossy caustics with MIS](../guides/mis.md))

**Next-event estimation.** A path tracer's shadow rays. At each surface point, the renderer
samples a light directly and tests whether it is visible.

**Pdf.** Probability density function. The density with which a sampling routine chooses a
direction or a point.

**Pass.** One round of tracing photons, building a map and using it. A progressive render is
many passes averaged.

**Photon.** A small packet of light power traced from a light. Not the physical particle.

**Photon beam.** A photon's whole flight path through a medium, stored as a line segment
rather than as points. ([Volumes](../guides/volumes.md))

**Photon map.** The photons of a pass, organised for fast search (`csk::PhotonMap`).

**Photon storing style.** The form of SPPM that stores the photons in the map and lets each
pixel gather them. Compare *visible points style*. ([guide](../guides/sppm.md))

**Pick.** A lookup that chooses one photon near a point at random and returns it with a scale
that keeps the estimate correct (`csk::pick`). Cheaper than a gather when one sample per
lookup is enough.

**Pixel footprint.** The area of a surface that one pixel sees. A lookup can use its radius to
limit the blur to about one pixel. ([Choosing a radius](../guides/radius.md))

**Progressive photon mapping.** Averaging many passes while the radius shrinks, so that the
image converges to the exact result.
([Choosing a radius](../guides/radius.md))

**Radiance.** The amount of light that travels along a ray, which is what a pixel measures.

**Radius.** The size of the disc over which a lookup averages. Large is smooth and blurry,
small is sharp and noisy. ([Choosing a radius](../guides/radius.md))

**Receiver.** The surface on which a caustic appears. See *caster*.

**Record.** The data your renderer attaches to each photon, usually its direction and flux
(`csk::RgbPhoton`). The library stores it and hands it back without reading it.

**Russian roulette.** Ending a path at random and scaling up the survivors, so that long paths
cost less and the result stays correct.
([Conventions](../reference/conventions.md#tracing-photons))

**Shading normal.** The normal used for lighting, from interpolation or a bump map, as opposed
to the normal of the geometry. ([Conventions](../reference/conventions.md#tracing-photons))

**Specular.** A perfect mirror or perfectly clear glass. Light from one direction leaves in
exactly one or two directions. Also called a delta surface.

**SPPM.** Stochastic progressive photon mapping, a progressive method in which every pixel
keeps its own radius. ([guide](../guides/sppm.md))

**Store.** Where photons collect while you trace them, before a map is built
(`csk::PhotonDeposits`).

**Throughput.** The fraction of light that survives along a path so far. The `beta` of the
tutorial's path tracer.

**View.** A small, copyable handle on a built map, which lookups take (`map.view<R>()`). It is
valid until the map is built again.

**Visible point.** The first matte surface point that a camera path reaches.

**Visible points style.** The form of SPPM that stores the visible points in the map and lets
each photon find the pixels it lands in. Compare *photon storing style*.
([guide](../guides/sppm.md))

**Volume photon.** A photon stored inside a medium such as fog, at a point where it collides.
The literature also calls it a photon point, and the header comments a volume point.
([Volumes](../guides/volumes.md))
