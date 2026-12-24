# Metropolis photon tracing

This guide shows how to build Metropolis photon tracing, the method of Hachisuka and Jensen
from 2011 [HJ11], on CausticsKit. It is for readers who know the method from its paper, and for
readers who are about to implement it. Read [Stochastic progressive photon mapping](sppm.md)
first, because the method runs inside its visible points style.

## The method in plain words

A photon tracer draws every photon path from fresh random numbers, so the paths spread evenly
over all the light in the scene. In a large scene, the camera sees a small part of what the
lights illuminate. Most photons then land where no pixel can use them, and the work of tracing
them is lost [HJ11 §2].

Hachisuka and Jensen trace the photons with a Markov chain instead. A photon path is fully
decided by the random numbers that its tracer consumes, so a vector of those numbers names one
path [KSA02 §2]. The chain moves from vector to vector. A path is *visible* if at least one
of its photons lands within the radius of a visible point [HJ11 §3.2]. One step changes
the current vector by a small amount, and keeps the change only if the new path is visible.
The chain therefore stays among the paths that the image needs.

Small changes alone can keep the chain in one lit region for a long time. Each step therefore
first tries a *uniform path*, a path from fresh random numbers, and jumps to it if it is visible
[HJ11 §4.2]. The uniform paths also measure which share of all paths is visible, and the image
needs this share as a scale [HJ11 §4.3].

The library has no chain, and it contributes two things to yours. Its emission and walk
functions draw no random numbers, so your vector can drive them. Its lookups decide whether a
path is visible. The vector, the changes to it and the counts remain yours.

## Step 1: trace a path from a vector of uniforms

The chain's *state* is a vector of uniform random numbers. Your photon tracer reads its
random numbers from the state, in a fixed order, where it used a generator before [HJ11 §6].
A path can need any number of them, so create each coordinate when the tracer first asks for
it [KSA02 §4]. The library's functions take the numbers as arguments.

```cpp
// state.next() returns the next coordinate of the state. g is the guide's view, as in the
// guiding guide.
csk::Vec2f const u_point{state.next(), state.next()};
csk::Vec2f const u_dir{state.next(), state.next()};
csk::guide::Sample const l = csk::guide::sample(g, u_point, u_dir);

// Russian roulette at a bounce. before and after are a scalar of the flux, for example its
// largest component, before and after the bounce.
float const p = csk::roulette_survival(before, after);
if (state.next() >= p)
    return;
flux = flux / p;
```

`csk::guide::sample` takes four numbers. `csk::guide::aim` and `csk::guide::aim_infinite` take
none. `csk::roulette_survival` returns a probability and leaves the test to you.
[Guided emission](guiding.md) explains these calls. Without a guide, your own light sampling
reads from the state in the same way.

## Step 2: decide visibility with the lookup

Build the map of visible points as the SPPM guide does, with `csk::Radius::deposited()`. A
photon at `x` then finds the pixels it counts for. A path is visible if any of its photons
finds one. The same visits are what the path adds to the image, so collect them.

```cpp
struct Splat {
    uint32_t pixel;
    csk::Vec3f phi;
};

// Traces the path that the state names. An empty result means the path is not visible.
std::vector<Splat> trace(State& state) {
    std::vector<Splat> out;
    walk(state, [&](csk::Vec3f x, csk::Vec3f wi, csk::Vec3f flux) { // your photon tracer
        csk::gather(view, csk::Query{x}, csk::Kernel::Uniform, [&](uint32_t j, float) {
            uint32_t const i = view[j]; // the pixel of visible point j
            out.push_back({i, beta[i] * bsdf(i, wi) * flux});
        });
    });
    return out;
}
```

`walk` and `bsdf` are your functions, and `beta[i]` is the camera path's throughput at pixel
`i`. Each photon carries the flux it would have in uniform photon tracing, with the number of
steps in the pass as the number of photons.

## Step 3: step the chain

One step traces one or two paths and adds the current path to the image [HJ11 Fig. 3]. The
chain runs through the whole render. Its state, its mutation size and its counts are therefore
declared once, and not once for each pass [HJ11 Fig. 3, §5.2]. Before the first step of the
render, draw uniform states until one is visible. That state is `current`. `uniform_state` and
`mutate` are your functions.

```cpp
// Once for the whole render, with the state `current`.
float size = 1.0f; // the mutation size
uint64_t accepted = 1, mutated = 0, visible_uniform = 1, steps_so_far = 0;

// In each pass, after the map of its visible points is built.
std::vector<Splat> splats = trace(current);
for (uint64_t step = 1; step <= n; ++step, ++steps_so_far) {
    State uniform = uniform_state(rng);
    std::vector<Splat> s = trace(uniform);
    if (!s.empty()) { // a visible uniform path replaces the current one [HJ11 §4.2]
        current = uniform;
        splats = s;
        ++visible_uniform;
    } else {
        State candidate = mutate(current, size, rng); // [HJ11 eq. 9]
        s = trace(candidate);
        ++mutated;
        if (!s.empty()) { // a mutation is accepted if its path is visible
            current = candidate;
            splats = s;
            ++accepted;
        }
        float const ratio = static_cast<float>(accepted) / static_cast<float>(mutated);
        size += (ratio - 0.234f) / static_cast<float>(mutated); // [HJ11 eq. 11]
    }
    for (Splat const& p : splats) { // the current path adds to the image in every step
        px[p.pixel].phi = px[p.pixel].phi + p.phi;
        ++px[p.pixel].m;
    }
}
```

The last line of the `else` branch adapts the mutation size, so that about 23.4% of the
mutations are accepted [HJ11 §5.2]. After the photon pass, update each pixel with
`csk::radius::sppm_update` as in the SPPM guide.

Each pass has new visible points, so the code traces the current state again when a pass
begins. The paper says only that a photon's power is always distributed with the current radii
[HJ11 §8.3], and the new trace is this guide's reading of that sentence. If the path is no
longer visible, it adds nothing until a uniform path or a mutation is visible.

## Step 4: scale the image

The chain's photons cover only the visible paths, so the image is too bright by the inverse
of the share of visible paths. Estimate that share from the uniform paths [HJ11 §4.3], and
multiply every pixel's estimate by it. Count the steps and the visible uniform paths over all
passes.

```cpp
float const v_c = static_cast<float>(visible_uniform) / static_cast<float>(steps_so_far);
```

## With a guide

- The four numbers of `csk::guide::sample` are coordinates of the state, like any other.
- Build the guide with `GuideDesc::power`. It chooses each light in proportion to its power and
  learns nothing, so a state names the same path in every pass. A learning guide changes at each
  `Guide::update`, and the paper gives no rule for learning from the paths of a chain.

## On a GPU

A lookup on a GPU answers for a whole batch, so many chains step together, one wave at a time.
Each chain stores the photons of its path in a GPU store with a radius of 0, and with the
chain's index in the record or in the 16 bits of `Deposit::host_bits`. Then
`map.find_pairs(csk::GpuQueries(store.arrays()), pairs, use)` finds every pair of a photon and
a visible point. Your kernel reads the chain of each pair's photon through
`csk::records(store.arrays())` and marks that chain as visible. [GPU rendering](gpu.md) explains
the batched lookup.

## Check your work

Render the same scene with uniform photon tracing for the same time [HJ11 §7]. The two images
must agree within noise. The paper reports no failure case, but it does not prove convergence
[HJ11 §8.3]. Where the camera sees a small part of the lit scene, the chain's image has less
noise. The ratio `accepted / mutated` settles near 0.234 in the scenes where the method helps
[HJ11 §7].

## Details

The [API reference](../reference/api.md) has every signature. The bracketed keys are listed in
[References](../reference/references.md).

- **A mutation** adds sgn(2ξ₀ − 1) × ξ₁^(1/θ + 1) to each coordinate and wraps the result back
  into (0, 1). Here θ is the mutation size, and ξ₀ and ξ₁ are uniform random numbers
  [HJ11 eq. 9].
- **Acceptance needs no random number.** The target is 1 for a visible path and 0 otherwise,
  so a mutated path is accepted exactly when it is visible [HJ11 eq. 10]. The method needs no
  path densities for the same reason [HJ11 §6].
- **The starting counts** are those of the paper's pseudocode [HJ11 Fig. 3].
- **A cull mask cannot decide visibility.** `csk::CullMaskView::keeps` is conservative. A
  photon it rejects reaches no visible point, but a photon it keeps can still find none. Use
  it to skip lookups, and take the answer from the lookup.
