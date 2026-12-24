# Spectral rendering

This guide shows how to store and look up photons in a renderer that traces wavelengths in place
of RGB. You need it when your path tracer is spectral. It assumes you have finished the
[tutorial](../tutorials/path-tracer.md).

## The idea: a photon's flux belongs to its wavelengths

A spectral renderer gives each path a few wavelengths, often four, and tracks one value for each
where an RGB renderer tracks three channels. The first thing to try is the tutorial's code with
the colour type swapped. A photon stores its flux as N numbers, and a lookup multiplies them by
the N numbers of the BSDF.

This code is correct only if both sides mean the same wavelengths. A photon's flux is known at
the wavelengths that its own path carried, and nowhere else. If the camera path carries other
wavelengths, the product pairs a flux at one wavelength with a BSDF value at another, and the
colours are wrong. You must therefore decide which camera paths may use a photon. There are two
ways.

| | One set per pass | Each photon its own |
|---|---|---|
| Who chooses the wavelengths | Your renderer, once per pass, for every photon and camera path | Each photon path and each camera path, apart |
| The record | `csk::SpectralPassPhoton<N>` | `csk::SpectralPhoton<N>` |
| The record holds | The flux at the pass's N wavelengths | The flux at N wavelengths, and those wavelengths |
| A lookup uses | Every photon it finds | Only the photons near the camera path's wavelengths |

Choose one set per pass if your renderer works in passes, as the tutorial's does. Every photon
then serves every lookup. pbrt-v4 works this way in its integrator for
[stochastic progressive photon mapping](sppm.md). Give each photon its own wavelengths where
photon paths and camera paths must sample their wavelengths apart.

## One set of wavelengths per pass

1. Sample the pass's N wavelengths before you trace anything. Your renderer keeps them. The
   library never sees a wavelength.
2. Trace the photons with that set, and push `csk::SpectralPassPhoton<N>` records.
3. Trace the camera paths with the same set. In the lookup, multiply the BSDF and the flux
   wavelength by wavelength.
4. Convert the result to RGB with the pass's set, as you convert the rest of the pass.

No example covers spectral rendering, so the code on this page is a sketch with your
renderer's names.

```cpp
constexpr std::size_t N = 4;
using Photon = csk::SpectralPassPhoton<N>;
csk::PhotonDeposits<Photon> deposits(dev);

// In the photon tracer. flux is a csk::Spectrum<N> at the pass's wavelengths.
block.push({x}, {wi, flux});

// On a camera path. f returns the BSDF as a csk::Spectrum<N>.
auto const view = map.view<Photon>();
csk::Spectrum<N> sum{};
csk::gather(view, {x}, csk::Kernel::Cone, [&](uint32_t i, float w) {
    sum = sum + f(view[i].dir) * view[i].flux * w;
});
L = L + beta * sum; // converted to RGB with the pass's wavelengths, like the rest of L
```

A `csk::Spectrum<N>` holds N floats. Its `+`, `-` and `*` work element by element, so the code
reads like the tutorial's. The build and the radius are the tutorial's too.

### Casters that disperse

A *dispersive* caster, such as a prism, bends each wavelength by a different angle. A path
through it is a valid path at one wavelength only. Hero wavelength sampling, the method of
Wilkie, Nawaz, Droske, Weidlich and Hanika (2014) [Wil14], keeps that wavelength, the *hero*,
and terminates the others at the interface [Wil14 §4.1]. A terminated set converts to RGB with
other pdfs than the full set. In pbrt-v4, the call is `TerminateSecondary`.

A photon path and a camera path of one pass can each terminate their wavelengths, apart from
each other. A lookup that joins them must convert with a terminated set if either side did. The
photon's side travels in `host_bits`, 16 bits of each deposit that belong to your renderer. The
[CausticsKit fork of pbrt-v4](https://github.com/CausticsKit/pbrt-v4) works this way.

```cpp
block.push({x, 0.0f, terminated}, {wi, flux}); // the third member is Deposit::host_bits

csk::gather(view, {x}, csk::Kernel::Cone, [&](uint32_t i, float w) {
    bool const hero_only = path_terminated || view.host_bits(i) != 0;
    rgb = rgb + to_rgb(beta * f(view[i].dir) * view[i].flux * w, hero_only); // your conversion
});
```

## Each photon with its own wavelengths

```cpp
using Photon = csk::SpectralPhoton<N>;
Photon photon;
photon.dir = wi;
photon.flux = flux;                // at the photon path's wavelengths
for (std::size_t c = 0; c < N; ++c)
    photon.lambda[c] = lambdas[c]; // those wavelengths
block.push({x}, photon);
```

A lookup may use a photon only if its wavelengths are near the camera path's. The test is
yours, and it goes in the fifth argument of `csk::gather`, the candidate test. Below, `lambda`
is the camera path's wavelength, and `window` is the largest difference that you accept.

```cpp
auto const matches = [&](uint32_t i) { return std::abs(view[i].lambda[0] - lambda) < window; };
csk::gather(view, {x}, csk::Kernel::Cone, visit, matches);
```

- **Most photons fail the test.** As Šik (2025) writes, "many photons will not be used"
  [Sik25 §2.4]. Expect to need more photons than with one set per pass.
- **With hero wavelength sampling**, test all N wavelengths of the photon against the camera
  path's hero wavelength. Where one matches, rotate the photon's channels so that it becomes
  the photon's hero [Wil14 §4.2].
- **The window needs a normalisation.** A lookup that accepts only a window of wavelengths must
  account for the window in its estimate. The library has no function for it, and the works
  cited here give no formula. The rule that follows is derived, from the box kernel that
  [Motion blur](motion-blur.md) uses over the shutter. With each photon's flux already divided
  by the pdf of its wavelength, divide an accepted photon's contribution by 2 × `window`. The
  check below decides whether your normalisation is right.

## Pick weights

A [pick](../concepts/glossary.md) chooses one photon in proportion to a weight, which is one
number for each photon. For RGB, it is the luminance of the flux. For a spectral record, give
one weight for each of the N samples. The photon's weight is the sum of weight × flux over them.

```cpp
csk::Spectrum<N> const y = /* one weight for each wavelength of the pass */;
csk::FluxLuminance<Photon> const weight{view, {y}};
csk::Picked const k = csk::pick(view, {x, u}, csk::Kernel::Uniform, weight);
```

- **Every sample needs a positive weight.** A pick is correct only if the weight is above 0
  wherever the flux is. A weight of 0 on a sample loses the light that only that sample carries.
- **With one set per pass**, use the luminance of each of the pass's wavelengths. Equal weights
  also pick without bias.
- **With own wavelengths**, fixed weights such as 1 / N each still pick without bias. For the
  luminance at each photon's own wavelengths, write the weight yourself, as any callable that
  takes a photon's index and returns a `float`. Pass your wavelength test to `csk::pick` as its
  fifth argument, as for `csk::gather`.

## Check your work

The check is the tutorial's, done for each colour channel, in a scene with a dispersive caster.
Render it for a long time with photons and by path tracing alone, with a large light so that
path tracing converges. The mean of each channel must agree within noise, over the whole image
and over the caustic.

| What you see | Likely cause |
|---|---|
| A caustic through a dispersive caster has the wrong colour and brightness | The lookup handles terminated wavelengths for one side only, the photon's or the camera path's |
| Every caustic has wrong colours, and they change from pass to pass | The photons and the camera paths of a pass do not carry the same wavelengths |
| With picks, a caustic lacks some colours | A sample that carries flux has a pick weight of 0 |

## Details

The [API reference](../reference/api.md) lists the records and their members.

**RGB at the deposit.** A third way converts the photon's flux to RGB when you store it, in a
`csk::RgbPhoton`. Such a photon serves every lookup [Wil14 §4.2]. The lookup then multiplies
the BSDF and the camera path's throughput in RGB, which is exact only where they are constant
within each channel.

**An RGB renderer with dispersion.** Cycles samples one wavelength λ at a path's first
dispersive surface and multiplies the throughput once by rgb(λ) / p(λ), with p the density of
the sample (`update_path_throughput_for_dispersion` in
`intern/cycles/kernel/integrator/path_state.h`). The photons of such a renderer stay
`csk::RgbPhoton` records. If you sample one RGB channel there instead, the throughput keeps only
that channel, divided by the probability of choosing it. A camera path that did so sees only
that channel of each photon, and its pick weight is that channel's flux.

**MIS over wavelengths.** Hero wavelength sampling divides a path's contribution by the mean,
over its wavelengths, of each wavelength's pdf over the hero's [Wil14 §3.2]. The division
matters only where the sampling of a path depends on the wavelength, as in a medium whose
coefficients differ between wavelengths. A photon lookup joins two paths into one. The paper
gives no formula for that case, so the rule here is derived from its §3.2, with the product of
the two paths' pdfs as the joined path's pdf. It needs one set of wavelengths per pass, with the
same hero for both paths.

- Keep each path's ratios, which are each wavelength's pdf over the hero's. Carry the photon's
  in a record of your own.
- At the lookup, multiply the two paths' ratios wavelength by wavelength, and divide the
  photon's contribution by the mean of the products.
- If either path terminated its wavelengths, only the hero is left and there is nothing to
  divide by.
- Do not divide by each path's own mean instead. Two sets of weights applied apart no longer
  sum to 1, and the result is biased.

The [pbrt-v4 fork](https://github.com/CausticsKit/pbrt-v4) divides this way in
`src/pbrt/wavefront/hybrid.h` (`SpectralDivisor`).

**Volumes.** `csk::SpectralPassBeam<N>` and `csk::SpectralBeam<N>` are the beam records of the
two ways. `csk::BasicHgMedium<csk::Spectrum<N>>` is the medium function for the records of a
pass's set ([Volumes](volumes.md)).

**On a GPU.** The weights of a GPU pick's `CSKRecordEnergy` cover at most 4 samples
([GPU reference](../reference/gpu.md)).

Bracketed keys refer to the [references](../reference/references.md).
