# Determinism

This page says which results are the same bit for bit from run to run, and what your renderer
must do to get them. You need it if you compare images in regression tests.

## The short version

On the CPU, four rules give the same image on every run, with any number of threads.

1. **Fill blocks by task, not by thread.** Block `b` receives the same photons in the same
   order on every run.
2. **Seed random numbers from indices.** A photon's numbers depend on the pass and the photon's
   index, and a pixel's on the pass and the pixel. Nothing depends on the thread or the clock.
3. **Sum in fixed point where the order of the visits is not fixed.** That is the case for
   every lookup of photon beams and every lookup through OptiX. `csk::FixedSum` is the tool.
4. **Compile and run your lookups the same way every time.** The lookups are templates compiled
   into your renderer, so their bits follow your compiler flags and the floating-point mode of
   your threads.

On a GPU the same rules apply, but OptiX does not promise the same bits from run to run. Two
GPUs, or a GPU and the CPU, agree statistically.

## Builds

A photon map's build is the same for any number of threads, also on your own task function
(`DeviceDesc::dispatch`). The photons have the same order, radii and time widths. The condition
is on the input: each block must have received the same deposits in the same order. A build
takes the blocks in increasing order of their numbers, so assign photons to blocks by index, as
`examples/path_tracer.cpp` does.

```cpp
util::parallel_for(blocks, [&](uint32_t b) {
    auto block = deposits.block(b);
    for (uint32_t i = b * block_size; i < (b + 1) * block_size; ++i)
        trace_photon(k, i, blocks * block_size, block);
});
```

A beam map's build is the same for any number of threads under the same condition. A CPU map
that finds its `Radius::knn` radii on a GPU (`PhotonMapDesc::knn_device`) is the map that the
CPU alone builds, bit for bit, unless two coordinates differ by less than about 1.1e-19
without being equal.

## Guide credits

`csk::guide::credit` adds each credit as an integer, so `Guide::update` gives the same guide
whatever order the credits arrived in and however many threads sent them [CK20 §5]. The
[API reference](api.md#guidecredit) gives the range of a credit.

## Lookups

**Order.** On the CPU, `csk::gather` visits the photons of a query in a fixed order, and
`csk::pick` chooses the same photon for the same map, query and `Query::u`. The order can change
between versions of the library. A beam gather and a lookup through OptiX visit in no fixed
order, so sum their visits with a `FixedSum`. A `csk::KList` keeps photons by its seed and the
order of the visits, so it repeats only where that order does.

**Compiler flags.** The lookups are compiled with your flags.

| Flag | Effect |
|---|---|
| Fused multiply-add (GCC and Clang `-ffp-contract`, nvcc `-fmad`) | Changes the last bits of weights and distances. For the same bits from two compilers, or from the CPU and a GPU, turn it off everywhere (`-ffp-contract=off`, nvcc `-fmad=false`, or MSVC `/fp:precise` for a target without fused instructions). |
| `-ffast-math`, `-ffinite-math-only` | Results depend on the compiler and its optimisation level, and a weight that is not finite can reach your visitor. Do not compile the code that calls `csk::gather_ray` with them, because it can miss photons [Ize13 §4.2]. |
| nvcc `--use_fast_math` | A photon whose distance is within rounding of its radius can fall on either side, and weights differ from the CPU's in the last bits. Do not compile `csk::gather_ray` or `csk::ray_visit` with it. |

**Floating-point mode.** A lookup runs in the mode of the thread that calls it. If some of your
threads set flush-to-zero and others do not, their lookups can differ for subnormal values.

## Order-free sums with `FixedSum`

`csk::FixedSum<N>` adds `N` channels of floats as integers, so the sum does not depend on the
order of its terms. It gives the same bits on the CPU and in device code.

```cpp
csk::FixedSum<3> sum;
map.gather(q, [&](uint32_t i, csk::beam::Hit const& h, float time_weight) {
    csk::Vec3f const v = medium(view[i], h, q) * time_weight;
    for (int c = 0; c < 3; ++c)
        sum.add(c, v[c]);
});
csk::Vec3f const L{sum.value(0), sum.value(1), sum.value(2)};
```

Here `map` is a `csk::BeamMap`, `view` is its view and `medium` is a `csk::HgMedium`. The
[API reference](api.md#fixedsum) gives the range of a term. Scale your terms into it by
multiplying by a constant before `add` and dividing the value by it afterwards.

## GPU

**Stores.** A GPU photon store keeps the deposits of a launch in the order of their slots,
whichever device thread stored first. A GPU beam store keeps the beams in the order of their
keys, so give each beam its own key.

**Several devices.** When each GPU downloads its store into a CPU store, give each GPU a fixed
block number.

**Builds.** A photon map built on a GPU without an acceleration structure, or with
`Radius::knn`, is the CPU's build of the same deposits, bit for bit. Subnormal coordinates,
times and squared differences of them are the exception, because the CPU build reads them as
zero.

**Lookups through OptiX.** OptiX calls any-hit programs in an order that it does not specify,
and the order changes with `build_quality`. A pick's choice follows that order. The probability
with which each photon is picked does not, so the image stays correct.

**Matching the CPU.** A gather summed with a `FixedSum`, in device code compiled with
`-fmad=false` and without fast math, gives the CPU's bits. In OptiX programs, sum with
`FixedSum`, not with fixed-point code of your own ([GPU reference](gpu.md#floating-point)).

## Check your work

Render the same scene twice and compare the two image files byte for byte, for example with
`cmp a.pfm b.pfm`. Then change the number of threads and compare again.

| What you see | Likely cause |
|---|---|
| Images differ between two runs with the same thread count | Random numbers seeded per thread or from the clock, or blocks numbered by thread |
| Images differ only when the thread count changes | Blocks numbered by thread, or a sum shared between threads |
| Only pixels with photon beams differ | Visits summed as floats. Use `FixedSum` |
| GPU runs differ from each other | Visits in an OptiX any-hit program summed as floats, or beams with equal keys |
| CPU and GPU differ in the last bits | Expected, unless the gathers are summed with `FixedSum` in device code compiled with `-fmad=false` and without fast math. Picks follow OptiX's order and do not match. |

Bracketed keys refer to the [references](references.md).
