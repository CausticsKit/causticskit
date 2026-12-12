# Photons in a spectral renderer

The library ships a record for each of the forms 1 and 4. What the record holds decides which
camera paths may use a photon: its flux is known only at its own path's wavelengths.

1. **One wavelength set a pass.** pbrt-v4's SPPM samples one set of four wavelengths an
   iteration, carried by every camera path and photon of the iteration
   (`src/pbrt/cpu/integrators.cpp`, `SPPMIntegrator::Render`). A stored photon then needs its
   flux at those wavelengths and no wavelengths, a `csk::SpectralPassPhoton<N>`; the visitor
   multiplies by wavelength and converts to RGB once with the pass's set, as pbrt's
   `film.ToOutputRGB` call there does. Every photon serves every path.
2. **Terminated wavelengths.** A path through a dispersive interface is possible at the hero
   wavelength alone and keeps only its channel [Wil14 §4.1]. pbrt-v4's `TerminateSecondary`
   changes the set's pdfs, and pbrt's SPPM terminates a photon's set also where the visible
   point's path did. Store the photon's state in `Deposit::host_bits`, and at the credit
   terminate the pass's set if the photon's bit or the camera path's flag says so, as the
   CausticsKit pbrt-v4 fork does (its CAUSTICSKIT.md, section 10, Secondary wavelengths).
   Miss either and a caustic through dispersive glass has the wrong colour and scale.
3. **Spectral MIS.** The balance heuristic over the set divides a path's contribution by the
   mean of its wavelengths' pdfs over the hero's [Wil14 §3.2]. On the photon side that mean
   belongs to the photon's path: the fork's record carries it (`r_u`), and the credit divides
   by it unless either side terminated its wavelengths. The camera path's own mean must not
   divide the credit too, as MIS on both sides apart is biased; without the photon's, a
   chromatic medium's photon weights are heavy-tailed (its section 9, Participating media).
4. **A photon's own wavelengths.** Where photons and camera paths sample wavelengths apart,
   the record holds the photon's wavelengths and its flux at each, as `csk::SpectralPhoton<N>`
   does, and a lookup uses only photons near the path's wavelengths, so "many photons will not
   be used" [Šik25 §2.4]. Hero wavelength sampling tests all four of a photon's wavelengths
   and rotates its channels to match [Wil14 §4.2]. The test goes in `gather`'s `accept(i)`;
   the estimate's normalisation for the window is the host's (unsourced).
5. **RGB at deposit.** An RGB record (`csk::RgbPhoton`) serves every lookup [Wil14 §4.2], but
   multiplies the receiver's f and the path's throughput in RGB, exact only where they are
   constant within each channel. At a path's first dispersive surface Cycles samples λ, making
   the path monochromatic, and multiplies its RGB throughput by rgb(λ) / p(λ), once
   (`PATH_RAY_SPECTRAL`; `update_path_throughput_for_dispersion`,
   `dispersion_throughput_weight`, `intern/cycles/kernel/integrator/path_state.h` at
   blender/blender 19b49268): its photon stays an `RgbPhoton`. A camera path that disperses
   too sees only its own channel: a host picking one masks each photon's flux to it in its
   visitor and pick weight, passing the channel as the pick's host word.

The check: [path-tracer.md](path-tracer.md)'s, per channel, with a dispersive caster.
