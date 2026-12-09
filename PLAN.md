# CausticsKit: plan for v1

Named OpenCaustics, with the prefix `oc`, until 2026-12-07. Every earlier commit carries those names, tag v0.1 and the untagged 0.2 among them. This text uses the new names throughout, also for them, except in quoted commit subjects and mr-sanders' branches `opencaustics-m2` and `opencaustics-m3`.

Revision 20, 2026-12-09. Revision 2 incorporated an independent review and the questions on motion blur, wavelengths and Metropolis; revision 3 is a second review against the mr-sanders code and the cited papers (changes listed in §13); revision 4 is a third review of the architecture and of the literature (changes in §14), and its three questions (Q17–Q19, §12) were decided the same day as recommended. Revision 5 records what M1 shipped (§15), revision 6 what M1b shipped (§16), revision 7 what M2 shipped (§17), revision 8 what M4 shipped (§18), revision 9 what M5 shipped (§19), revision 10 what M3 shipped (§20), revision 11 the user's decisions of 2026-12-05 and M6's first session (§21), revision 12 the user's decisions of 2026-12-07, the FG+ study and that day's two tags (§22), revision 13 what M6's second session landed (§23), revision 14 the beam gather on a BVH of the library's own, on the branch `m6-bm2` (§24), revision 15 its eight lanes picked by the CPU on Linux x86-64, on the branch `m6-bm3` (§25), revision 16 the user's answers of 2026-12-08, with that pick on macOS for x86-64 as well, on the branch `m6-bm3-allplat` (§26), revision 17 the same with MSVC, on the branch `m6-bm3-windows` (§27), revision 18 the cull mask on the GPU, on the branch `m6-gpu-cull` (§28), revision 19 the Knn radii on a GPU device, on the branch `m6-gpu-knn` (§29), and revision 20 the kd order built on the device, on the branch `m6-gpu-kd` (§30). Sources are in §1 and cited as `[key §section]`; "unsourced (MRS)" marks a heuristic taken from mr-sanders without external backing.

## 0. Decisions at a glance

**Design rule: flexible, and convenient for any engine.** Every decision below is checked against this rule:
- The library imposes no scene, colour, spectral, phase, random-number, threading or memory model. The host supplies each of these, or accepts a default.
- Every policy is a composable choice, not a mode.
- A simple host gets working caustics from the ready-made defaults (§4.5), and an advanced host replaces any part.

1. **What it is.**
   - CausticsKit provides photon-mapping building blocks that a renderer composes: deposit storage, lookup structures, density estimation, radius schedules, emission guiding with feedback, and approximate MIS.
   - The host keeps its scene, rays, BSDFs, phase functions, lights, colour space, random numbers, film and render loop. The library never traces a scene ray and never draws a random number of its own (one documented exception, §6).
   - This is Open PGL's division of labour [PGL].
2. **Two layers.**
   - The **core** is header-only C++17 and compiles for host and CUDA device (`CSK_HD`). It holds the hot paths: lookups, emission warps, MIS, feedback credit and the beam kernel. Hosts call it on the CPU and from inside their own OptiX programs.
   - The **runtime** is a compiled library with a C ABI and a header-only C++ RAII wrapper. It owns builds, learning, memory, errors and threads.
   - Precedent: NanoVDB [NVDB] and the user's Open PGL `flat` export [PGLfork].
3. **Records are generic.**
   - The library stores each deposit as a 24 B node (position, radius, subtree reach, split axis, 16 host bits), with the host's record beside it as payload, in the same order. The payload belongs to the host: flux in any representation (RGB or N spectral samples), direction, guide id, MIS pdf.
   - Whatever the library needs from that payload (pick weight, phase, medium terms) comes through host functors. So the library imposes no colour space, spectral model or phase function.
   - mr-sanders' `SurfacePhoton` (pos, dir, flux, radius, reach, pair, cell, bits, pdf) splits into the node and a payload, and guide pair and cell merge into one u32 id: on the host in M2, which until M3 rebuilds the device's struct from them at upload, and on the device in M3. A deposit stays 56 B and results stay bitwise.
   - **Public fields (Q17, decided).** Only `pos`, `radius` and `host_bits` are public; `reach` and `axis` are reserved for the library. They belong to the kd-tree and are unused on the GPU, and as public fields they would fix the structure at 1.0. M1 measured the library owning a private node array, the host's record payload only, faster on the CPU in every case and adopted it. M3's GPU ABBA found it slower on the GPU (§12), so the split stays on the CPU and in a GPU map under no accel (the kd walk's), and a GPU map under an IAS or GAS interleaves each record and its node (`optix::Photon<R>`).
4. **Flavours come from composition, not flags.**
   - There are five choice points: emission guide E, radius policy R, kernel K, estimator X and combination M. Beams, time, wavelength and feedback are features the host opts into with data.
   - A lookup's kernel radius is always min(photon radius, query radius) (MRS `photon_kernel_radius`), so every estimator works with every radius policy on the CPU. The three combinations v1 doesn't support are refused at build with an error, never run wrongly: timed deposits with `Global` (§3.3), and `PerQuery` and `GatherKnn` on the GPU (§6), where a PerQuery map still uploads without an acceleration structure, for the kd walk.
5. **Devices.**
   - CPU: the migrated scalar code, with SIMD added only where it is measured to help (M6).
   - GPU: OptiX custom-primitive GASs with inverse radius search [Evan21, Kern23]; the device code is the core headers, compiled into the host's modules.
6. **Migration gate.** mr-sanders moves onto the library bit-exactly on CPU and on a single GPU, and statistically on xpu and multi-GPU, where its split between devices is dynamic. Changes that alter results come later and are gated by t1, ABBA benchmarks and peak memory.
7. **License.** Dual Apache-2.0 OR MIT, with DCO sign-off (Q1, decided). Closed-source renderers can embed, modify and ship it (§8).

## 1. Sources

| Key | Source |
|---|---|
| CK20 | Conty, Kulla. *Adaptive Caustics Rendering in Production with Photon Guiding*. EGSR Industry 2020 (`~/Downloads/egsr_2020_caustics.pdf`) |
| Kern23 | Kern, Brüll, Grosch. *Accelerating Photon Mapping for Hardware-Based Ray Tracing*. JCGT 12(1) 2023 (local). Code: github.com/SirKero/RTProgressivePhotonMapper |
| Grit18 | Grittmann et al. *Efficient Caustic Rendering with Lightweight Photon Mapping*. CGF 37(4) 2018 (local) |
| FG+ | Kern, Brüll, Kastning, Grosch. *Guided ReSTIR FG+: Photon Resampling for Large Scenes and Many Lights*. EGSR 2026 (DL-only track), DOI 10.2312/sr.20261001 (CC BY 4.0; local). Code: github.com/TU-Clausthal-Rendering/Guided-ReSTIR-FG-Plus, studied at 9fb64c3, none copied (§22) |
| Šik19 / Šik25 | Šik, Křivánek. *Implementing One-Click Caustics in Corona Renderer*, EGSR Industry 2019 (local); Šik, ch. 3 of PG25 |
| PG25 | Herholz et al. *Path Guiding in Production and Recent Advancements*. SIGGRAPH 2025 course (local); ch. 1 covers Open PGL integration |
| PGL / PGLfork | Open PGL 0.8 (`~/Documents/upstream-openpgl`); the user's fork (`~/Documents/openpgl/FORK.md`) |
| Jen96 / Jen01 / Jen01c | Jensen. *Global Illumination using Photon Maps*, EGWR 1996; *Realistic Image Synthesis Using Photon Mapping*, 2001 (§5.2 scattering and roulette, §6.3 balanced kd-tree, §6.4 nearest photons, §7.1–7.3 radiance estimate, §7.4 filters; book numbers not re-read). **Jen01c:** Jensen, Christensen, Suykens. *A Practical Guide to Global Illumination using Photon Mapping*, SIGGRAPH 2001 Course 38 (read in revision 4). This is what the MRS code cites as "Jensen 2001": §2.1.2 photon tracing and roulette, §2.2.1–2.2.2 balanced kd-tree and balancing, §2.3.1 radiance estimate and the disc lookup (Fig. 2.9), §2.3.2 cone and Gaussian filters, §2.3.4 locating the nearest photons, ch. 3 importance-driven photon maps. Library code cites Jen01c, which is free to read, and the two numberings are no longer in conflict |
| HOJ08 / JC98 / BMP77 | Hachisuka, Ogaki, Jensen. *Progressive Photon Mapping*, TOG 27(5) 2008 (the per-point radius and flux update that HJ09 and pbrt3 use; CK20 §3 names it as its basis). Jensen, Christensen. *Efficient Simulation of Light Transport in Scenes with Participating Media using Photon Maps*, SIGGRAPH 1998 (volume photons, which Jar08 builds on). Breiman, Meisel, Purcell. *Variable Kernel Estimates of Multivariate Densities*, Technometrics 1977 (the variable kernel method, as cited by Jar08 §3.5) |
| PP98 / SW00 / Fan05 | Earlier emission and storage guiding, for the E interface's lineage: Peter, Pietrek. *Importance Driven Construction of Photon Maps*, EGWR 1998; Suykens, Willems. *Density Control for Photon Maps*, EGWR 2000 (both through Jen01c ch. 3). Fan, Chenney, Lai. *Metropolis Photon Sampling with Optional User Guidance*, EGSR 2005 (M9; cited from memory) |
| GKDS12 / HPJ12 / UPBP / Igehy99 / Sch07 | Georgiev et al. *Light Transport Simulation with Vertex Connection and Merging*, TOG 31(6) 2012; Hachisuka, Pantaleoni, Jensen. *A Path Space Extension for Robust Light Transport Simulation*, TOG 31(6) 2012; Křivánek et al. *Unifying Points, Beams, and Paths in Volumetric Light Transport Simulation*, TOG 33(4) 2014 (all three as cited by CK20). Igehy. *Tracing Ray Differentials*, SIGGRAPH 1999 (footprints; as cited by Šik25 §4.1). Schjøth et al. *Photon Differentials*, GRAPHITE 2007 (cited from memory; §3.4) |
| HJ09 / KZ11 / KD13 | Stochastic PPM, TOG 2009; Knaus, Zwicker, TOG 30(3) 2011 (recurrence; variance O(N^-α), bias O(N^(α−1))); Kaplanyan, Dachsbacher, *APPM*, TOG 2013 (α = 2/3, as cited in Kern23 §3.1) |
| Jar11 / Jar08 / PPB11 | Jarosz et al. *Comprehensive Theory of Volumetric Radiance Estimation*, TOG 30(1) 2011 (§7.3 beam × beam 1D, as cited by MRS); *The Beam Radiance Estimate for Volumetric Photon Mapping*, CGF 27(2) 2008 (read in revision 4: §4 gives each photon the distance to its n-th nearest photon as its radius, the variable kernel method of BMP77 (§3.5), and reuses the balanced kd-tree as a bounding-box hierarchy over the photon discs, Algorithm 1; the pilot search may use m < n photons, with r = d_m·∛(n/m)); *Progressive Photon Beams*, TOG 30(6) 2011 |
| Nov18 / CJ02 | Novák et al., volumetric MC STAR, CGF 2018 (§5.2.2 track-length, as cited by MRS); Cammarano, Jensen, *Time Dependent Photon Mapping*, EGWR 2002 |
| Sil86 | Silverman. *Density Estimation for Statistics and Data Analysis*, 1986 (§2.6 variable kernel, §5.3 adaptive kernel, §2.10 bounded domains). The MRS code cites sec. 5.4 for the Np-nearest radius; reconcile in M1 with Jen01 |
| Evan21 / Zhu22 | Evangelou et al. *Fast Radius Search Exploiting Ray Tracing Frameworks*, JCGT 10(1) 2021 (inverse search; kNN with RT); Zhu, *RTNN*, PPoPP 2022 |
| Wald22 | Wald. *GPU-friendly, Parallel, and (Almost-)In-Place Construction of Left-Balanced k-d Trees*, arXiv:2211.00120, 2022 (a tag a point and one sort by tag, then coordinate, a level, §3.1; §7.1 suggests tag and coordinate in one 64-bit key, which its code does not do) |
| HJ10 / Mara13 / Dav14 | GPU photon hashing, with cells sized or searched by the largest radius (HJ10; Mara13 Listing 3) or one global radius (Dav14 §6.1): Hachisuka-Jensen 2010; Mara et al., I3D 2013; Davidovič et al., TOG 33(3) 2014 |
| GeoTR / SmallVCM | Georgiev, *Implementing VCM*, 2012 (local); SmallVCM `vertexcm.hxx` (radius r₁·i^((α−1)/2)) |
| pbrt3 / pbrt4 | `pbrt-v3/src/integrators/sppm.cpp` (γ = 2/3 per-pixel update) and its book, *Physically Based Rendering* 3rd ed. §16.2 (§16.2.5 the visible-point grid, §16.2.6 photons crediting it); `pbrt-v4/src/pbrt/cpu/integrators.cpp` `SPPMIntegrator`, which shares one wavelength set and one time sample per pass (`passLambda`, `timeSample`); pbrt-v4 `SampleDiscrete` remapping |
| HJ11 / Kel02 | Hachisuka, Jensen. *Robust Adaptive Photon Tracing Using Photon Path Visibility*, TOG 2011 (visibility target, replica exchange with uniform samples, normalization from visible uniform samples, 23.4% acceptance after Roberts et al. 1997); Kelemen et al., primary-sample-space mutations, CGF 2002 |
| JO20 | Jarzynski, Olano. *Hash Functions for GPU Rendering*. JCGT 9(3) 2020 |
| Vit85 / Vea97 / Wald14 | Vitter, reservoir sampling, 1985; Veach thesis §3.7.6 (adjoint BSDF), §5.2 (refraction), §5.3 (shading normals); Wald et al., *Embree*, TOG 2014 (SoA leaf blocks; per-ISA namespaces with runtime dispatch) |
| Emb / OIDN / OptiX / CUB | Embree 4 API (`rtcBuildBVH`, user geometry, `rtcPointQuery`, error function and memory monitor, one each per device; `EMBREE_API_NAMESPACE`; the recommendation to run with FTZ/DAZ); OIDN error callback and `OIDN_API_NAMESPACE`; OptiX 9 Programming Guide; CUB `DeviceSelect` (stable) |
| OIIO / OSL / MX | Installed headers of OpenImageIO 3.2 (`oiioversion.h`, `nsversions.h`, `errorhandler.h`, `parallel.h`, `simd.h`), Open Shading Language (`rendererservices.h`, `rs_free_function.h`, `oslexec.h`) and MaterialX 1.39 (`MaterialXCore/Generated.h`), read for §4.2, §7 and §8. Their test harnesses and MaterialX's specification are cited from memory, not re-read |
| NVDB | Museth. *NanoVDB*. SIGGRAPH 2021 Talks |
| LGW13 | Le Grand, Götz, Walker. *SPFP: Speed without compromise, a mixed precision model for GPU accelerated molecular dynamics simulations*. Comput. Phys. Commun. 184(2), 2013 (64-bit fixed-point force sums) |
| LdR14 | Lagarde, de Rousiers. *Moving Frostbite to Physically Based Rendering 3.0*. SIGGRAPH 2014 course notes (§4.6 the sun, §5.1.1 camera settings) |
| MRS | mr-sanders at 230e2ac: code and commits 21a7dd4, ec10db5, 2bdc5f3, e97fb4a, 4cf0b4c, adda0d3, 7624379, 38805f4. `scripts/verify.py`, `bench_ab.py`, `measure_peak.py` and `tests/` are git-ignored there, so the commit doesn't pin them: M0 snapshots the versions the gates use |
| Tasking | Host-provided task dispatch in middleware: PhysX `PxCpuDispatcher`, Jolt Physics `JobSystem`; Embree's optional internal tasking system |
| Licensing | Apache-2.0: Embree, OIDN, Open PGL, pbrt-v4, Cycles. Dual Apache-2.0 OR MIT: O3DE, Bevy, Rust |

## 2. The current solver: what moves and what stays

mr-sanders implements CK20 with beams, motion blur, dispersion, CPU and OptiX paths. Everything below is under `src/sanders/`.

| File | Content | Destination |
|---|---|---|
| `render/caustics/photon_tree.h` | `SurfacePhoton`, `walk_photons`, cone-kernel pick, `photon_query`/`photon_picked`, `seen_luminance` | core: walk, kernel, pick. The record becomes the library's 24 B node (refracted/chain/backfacing in its 16 host bits) and the MRS payload beside it (dir, flux, one u32 guide id replacing pair + cell, `light_pdf`): still 56 B a deposit. `seen_luminance` becomes the MRS weight functor. The walk is host-only today (not `SANDERS_HD`); the library's copy is `CSK_HD` again (Q19), and MRS keeps calling it on the CPU only |
| `render/caustics/photon_map.*` | parallel kd build, Np-nearest radii, time widths, reach | runtime (CPU) |
| `render/caustics/photon_time.h` | `PhotonTime`, `time_kernel` | core. `PhotonShutter`, `MotionBounds` stay in the host |
| `render/caustics/caustic_guiding.*`, `caustic_tags.h` | pairs, priors, table, fixed-point feedback, update, tags | runtime and core. The host supplies one prior weight per pair (§4.1); MRS keeps its own prior code (power, 7-point mean pdf, floors) and calls the library's eq. 1 helper. `caustic_nee_weight`, `background_*_weight` and the light and bounce includes of `caustic_tags.h` stay in the host |
| `render/caustics/caustic_tagging.*` | caster auto-detection by OSL probing | host |
| `render/caustics/photon_kernel.h` | guided emission, `start_photon`, `photon_scatter`, `PhotonSampler` | warp and aim go to core; roulette becomes a core helper. Walk, scatter and sampler stay in the host |
| `render/caustics/photon_tracer.cpp` | CPU photon walk, media windows, beam chunking | host |
| `render/caustics/photon_beams.*`, `beam_gather.h` | Embree beam BVH, gather, time radii; beam record; `beam_estimate`; `BeamSum` | runtime (BVH) and core (closest approach, randomized width, kernel, fixed-point sum). `beam_estimate` hard-wires `HGPhase`, `caustic_photon_weight` and the record's `sigma_t` today: these, the other medium terms and AOV filing go into the MRS beam functor. The BVH is created through the host's `bvh::new_scene`; the library creates its own scene with the same flags |
| `render/caustics/caustic_lookup.h` | `caustic_receives`, `caustic_admits`, `caustic_estimate` | host |
| `render/bounce_kernel.h` (part) | Np, eqs. 8–9, `caustic_pl`, `CausticChain` | core: the weights and the chain's pb. `CausticChain`'s medium, refracted and held fields and AOV classing stay in the host, which wraps `mis::Chain` |
| `lights/light_list.h` (part) | photon origin, intensity, infinite direction, `caustic_light_pdf` | host |
| `render/medium_kernel.h` `beam_query` | window sample, cull distance, pixel width | cull and width math go to core; medium sampling stays in the host |
| `render/render_engine.cpp` | pass schedule and photon budget, per-pass retrace, guide update | host. The library takes counts |
| `gpu/path_pool.cpp`, `gpu/accel.*` (`BoxAccel` on `Accel::build`) | uploads, photon and beam GASs, feedback, stable compaction, waves, `photon_gap` | uploads, GASs (the library's own build, with options identical to `BoxAccel`), feedback and compaction go to `csk::gpu`. Waves, tracing and `photon_gap` stay in the host |
| `gpu/kernel/shade.cu` | photon intersection and any-hit programs | program bodies go to core `optix`; the programs stay in the host |
| `gpu/kernel/trace.cu`, `march.cu` | three programs and hit groups: `__intersection__beam` (query from `params.beam_requests`, 6-word sum), `__intersection__beam_refracted` (plus 2 words for the refracted-AOV pointer; the split is chosen by hit group); `__intersection__beam_varying` (`BeamGather` by pointer in 2 words, calls the host's `window_sample`); beam raygen | the beam kernel becomes a core body that takes the query and sum by argument; the programs stay in the host |
| `math/` (Vec, `Frame`, `concentric_disk_sample`, `Distribution2D` and its view, `sample_cdf_1d`/`build_cdf_1d`, `one_minus_epsilon`), `lights/reservoir.h` `StreamPick` (which includes OpenQMC headers), and `color/color.h` `luminance` | math substrate; luminance reads the host's render space | the library carries private copies (`csk::detail`) copied at the move, so results match bit for bit; `StreamPick` is copied without its OpenQMC includes. mr-sanders keeps its own for non-caustic code. Luminance always comes from host functors |
| `tests/render/test_photon_{map,beams}.cpp` | unit tests, both stale: the beam test is disabled in `tests/CMakeLists.txt`, and the map test calls old signatures of `build` and `photon_query` | repaired against the library API in M1, not ported as they are |

The moved code uses C++20 (bit-field default initialisers, `std::span`); the public core headers are C++17 (Q2), so those spots are rewritten at the move.

**Departures from CK20** (kept in v1 for parity; Q4 and Q5 cover changing them):
- **Guide layout.** Each pair gets a fixed 16×16 tile stacked as rows, giving L·C·256 cells. CK20 packs an atlas (§4.2) whose total size is tied to the image (§4.3).
- **Photon radius and visibility.** The radius is the distance to the 16th nearest photon in the pass (variable kernel, Sil86 §2.6), clipped to the pixel footprint. Visibility is credited only through clipped picks; CK20 credits over the unclipped footprint (§4.3, §6.1).
- **Pick weight.** luminance × cone kernel (MRS 2bdc5f3), where CK20 uses energy / r².
- **First pass.** It contributes; CK20 §5 discards it and rescales the second pass.
- **Priors.** MRS uses w_lo = light power / mean NEE pdf over 7 points on the caster sphere, with Ω unclamped, and keeps CK20's S_lo (eq. 1). CK20 uses mean radiance/pdf from the target centre and clamps Ω to the camera plane (§4.2).
- **Lights NEE never draws** are dropped (this follows from eq. 8 with P_l = 0).
- **Schedule.** Passes quadruple (8/32/128 spp), split so each holds at most the photon budget, with at least 1024 photons per pass. CK20 uses spp = 2n − 1.
- **Not a departure:** the blend t = 1/(k+1) at photon pass k equals CK20's 1/n.

**Unsourced MRS heuristics** (moved as they are; M6 may revisit):
- the time neighbourhood M = max(2Np, ∛n), n counting timed deposits only (the code sources the 2Np term to CJ02 §7.1; the ∛n term is unsourced);
- beam photons = clamp(cap/500, 2000, 64000);
- beam chunks 16 widths long;
- cone narrowing 1/√(n·p_beam);
- a 5% pad on the caster sphere;
- 8-photon kd leaves with reach pruning;
- beam pixel-width fallback of 0.05·w when the pixel width is unknown, and the beam radius floor of pixel angle × camera distance (the floor needs the camera at deposit time, so it stays in the host's deposit code);
- the parallel-line cut at sin² < 1e-5 in the beam × beam estimate (the code cites SmallUPBP);
- prior floors of 1e-6 and 1e-8, and p_avg = 1 for infinite lights (these stay in the host with the prior, §4.1).

## 3. v1 scope

### 3.1 Choice points

| Point | v1 options | Source |
|---|---|---|
| **E. Emission guide.** `sample(path, u_point, u_dir)` returns {light, id, u′_point, u′_dir, density, target}; plus `credit(id, w)` and `update(k)` | `Power`: light ∝ host power, chosen with u_point.x remapped as in pbrt-v4 `SampleDiscrete`; direction samples pass through. `Pairs`: CK20 pair and cell table, cone toward the caster sphere, first-hit rejection; u_point passes through | Jen96, pbrt4; CK20 §4.1–4.3, §5 |
| **R. Radius policy** (what the build writes into each photon's radius) | `Knn(Np)`; `Global(r0, α)`, where α = 1 means fixed; `PerQuery`, with the radius supplied per query (CPU only, §6); `Deposited`: the build keeps the radius the host wrote at the deposit, e.g. CK20's emission footprint (`Aim`'s cone over sqrt(n), n photons a pass) or a photon ray differential | Jar08 §4, BMP77, Sil86 §2.6; KZ11, KD13; HOJ08, HJ09, pbrt3; CK20 §4.3 eq. 5 and §6.1 |
| **K. Kernel** | `Cone`, `Uniform`; `Biweight` in the core, for volume points | Jen01c §2.3.2; HJ09; Jar08 eq. 22 |
| **X. Estimator** | `Pick`: one photon ∝ kernel × host weight. `Gather`: radius-bounded visitor. `GatherKnn(k)`: query-centred k nearest by max-heap (CPU). `Gather<K>`: K-photon reservoir weighted n / min(n, K), the visitor `csk::KList<K>` of `gather` on the CPU and of `csk::optix::gather` on the GPU | CK20 §6.1 (weight per MRS 2bdc5f3); Jen01 §7; Jen01 §6.4, §7.3; Kern23 §3.8, Vit85 |
| **M. Combination** | `None`: standalone, the host stops at the first non-specular vertex or suppresses caustic paths. `ApproxMis`: eqs. 8–9 with chain state | pbrt3; CK20 §7 |

**Why `Deposited` is in v1.** It is the radius CK20 itself uses: a photon's footprint comes from its emission cell's density (eq. 5), and the lookup clips it to the pixel footprint (§6.1). MRS replaced it with `Knn`, which stays the migration's policy. `Deposited` is also the cheapest policy, since the build writes nothing, and with `Global` it is one of the two that need no neighbour search, so device-traced photons can stay on the device (§6).

**Candidate test (every estimator).** A lookup takes an optional host predicate `accept(i)` that runs before photon i enters the pick, the sum, the heap or the K-list.
- A host rejects photons collected across corners and thin geometry there, e.g. by comparing a stored photon face normal with the receiver's, as Kern23 does in its any-hit program (§3.6) and, before the reservoir, in its intersection program (§3.8).
- Jensen's disc, the search sphere compressed along the surface normal [Jen01c §2.3.1, Fig. 2.9], is not in v1 (Q20).
- It can't be left to the visitor: `GatherKnn` takes its area from the k-th accepted photon, and `Gather<K>` weights by the accepted count n, so a rejection after selection biases both.
- MRS applies its side tests to the picked photon only: `backfacing` zeroes it at a bounding dielectric, and `caustic_admits` rescales its lobes per bucket, which is no yes/no test. Moving them into the predicate, or into the weight as a zero, changes the pick's sum and which photon is picked, so M2 keeps them after the pick, passes no `accept`, and weighs by `seen_luminance` alone (§10 gates). Moving them before the pick is a later, gated change (M6).

**Features** (opted into by data, not by flags):
- **Beams** [Jar11 §7.3, CK20 §6.2.1–6.2.2, Nov18 §5.2.2]. Phase, σ and transmittance come from the host functor. v1 gathers them on CPU and GPU, but the host traces them on the CPU only (MRS `photon_gap`).
- **Volume points** (Corona 2025's volumetric caustics [Šik25 §4.1–4.2, Jar08]; Q16). The host deposits ordinary records at medium scatter vertices into a second `PhotonMap`, and a camera segment gathers every photon within its kernel radius of the ray (the beam radiance estimate). The host functor applies transmittance along the camera ray, phase and scattering terms.
  - The radius follows the existing rule, min(photon radius, query radius), where the query radius may grow linearly along the ray: Corona's conical beams from ray differentials.
  - Corona stores only the first scatter in a volume after a glossy vertex and then ends the photon path; that is a host deposit choice, documented as the default recipe.
  - This is the simple path to volume caustics: no beam chunking, and heterogeneous media need only the camera ray's transmittance, which the host already has. Corona chose it over lower-variance estimators for that reason. Beams stay for hosts that want them.
  - CPU in v1. On the GPU the photon boxes are the right structure for a long ray, but I found no published source for it, so it is an M6 experiment.
- **Visibility feedback**, kept separately for surfaces and beams [CK20 §5]; volume points credit the same way as surface picks.
- **Time and wavelength** (§3.3).

### 3.2 Flavours as compositions

| Flavour | E | R | X | M |
|---|---|---|---|---|
| CK20 hybrid (mr-sanders) | Pairs | Knn(16), query radius = footprint | Pick | ApproxMis |
| CK20 as published | Pairs | Deposited (emission footprint), query radius = footprint | Pick | ApproxMis |
| Jensen caustic map [Jen96, Jen01 §7] | Power | PerQuery (query radius = search bound r_max) | GatherKnn(k) (CPU) | None; host suppresses PT caustic paths after a diffuse bounce (MRS `suppress_caustic`) |
| Variable-kernel caustic map | Power | Knn | Gather | None, as above |
| PPM, global radius [KZ11, Kern23] | Power | Global(α = 2/3) | Gather or `Gather<K>` | None |
| SPPM, classic [HJ09; pbrt-v3 §16.2.5] | Power | Deposited (pixel radius) | point Gather, q.r = 0 | None |
| SPPM, photon storing [HJ09, pbrt3] | Power | PerQuery (CPU) | Gather | None; NEE at the visible point, photons from bounce 1 on |
| SPPM without shrinking | Power | Global or PerQuery with α = 1 | Gather | None |
| Metropolis (M9, §3.3) | host chain feeding Pairs or Power | Global, or query radius = footprint | Pick or Gather | ApproxMis or None |

The two SPPM rows put opposite sides in the map. Classic, pbrt's style, deposits the visible points at their pixels' radii, and each photon hit point-queries them during the walk; photon storing deposits the photons, and each visible point gathers them at its pixel's radius. Both accept exactly the pairs with d² < r², r the pixel's radius (`csk::gather`'s open ball), so their images differ only in summation order (M1b's cross-mode gate).

### 3.3 Motion blur, wavelengths, Metropolis

- **Motion blur.** Both published strategies are supported.
  - **Per-path time (default):** each photon path draws a time over the shutter. Deposits store (t, h), and lookups weight them with a box kernel reflected at the shutter ends [CJ02, Sil86 §2.10, Šik19 §3.4, Šik25 §2.4, MRS adda0d3].
    - h adapts per deposit: the Np nearest in time among M spatial neighbours (§2 lists what of the M rule is sourced).
    - A timed surface build also overwrites the photon's spatial radius with the radius of its time neighbourhood (MRS `photon_map.cpp`), so time and the R policy are coupled: in v1 timed deposits are defined for `Knn` only, and `Global` with per-path time is refused at build until someone defines and sources it.
    - Paths the host's `MotionBounds` shows never meet anything moving get the whole shutter, so static caustics lose no sharpness.
    - Beams differ: only h is set, from beams of other photons found by a point query at the beam's midpoint.
  - **One time per pass, shared by camera and photons** [pbrt4]: exact, but it strobes until many passes accumulate. It needs nothing from the library.
- **Wavelengths and spectral rendering.** The payload is host-defined, so flux can be RGB or N samples with their wavelengths. The library never touches colour.
  - **RGB with dispersion:** hero channel. A dispersed photon carries one channel, and the weight functor makes a dispersed camera path see only its own channel, so matching is exact. Šik25 §2.4 gives the principle (a photon carries a wavelength and a lookup considers only similar ones); the RGB hero channel with exact matching is MRS's.
  - **Spectral (a), v1:** one wavelength set per pass, shared by camera paths and photons [pbrt4]. Matching is exact. The cost is colour noise correlated per pass, which is fine for standalone flavours and to be measured for the hybrid.
  - **Spectral (b), v1.x:** per-path wavelengths, with lookups considering photons of similar wavelength [Šik19 §3.4, Šik25 §2.4]. Corona doesn't publish its kernel. Reusing the time kernel's adaptive box over normalized λ is our extension, to be validated against (a) (Q11).
- **Metropolis photon guiding (M9, after v1.0; Q13).** The host brings its own random numbers.
  - **Host:** its photon walk is a deterministic function of a primary-sample vector that the host's chain mutates [Kel02]. Every random decision comes from that vector, including media PRNG seeds. The host feeds those numbers to `guide::sample` as usual; Corona composes its chains with an emission warp exactly this way [Šik25 §3.2].
  - **Library, only the reusable parts:**
    - A visibility map that defines the target: HJ11's "the path contributes to a visible point"; Corona's map of successful lookups × 1/d² to the camera, with a voxel grid for volumes [Šik25 §2.2, §4.2]; Kern23 §3.7's hash-grid mask as the simplest HD form.
    - Header-only chain helpers that consume host uniforms: Kelemen mutation; HJ11 replica exchange with uniform samples, normalization, and adaptive step size toward 23.4%; Šik25 §3.1's one chain per light group and §3.4's repetition limit.
    - A multiplicity weight on deposits, so a rejected step doesn't store duplicate records.
  - **Constraint:** repeated states are correlated samples, so per-photon kNN radii collapse. Metropolis uses Global or footprint radii, as Corona does with ray-differential radii [Šik25 §4.1] and HJ11 with PPM radii.
  - **GPU:** host-side chains are possible, but I found no production precedent, so it is an experiment.

### 3.4 Out of scope for v1

- **BPT connections and full VCM/UPS MIS** [CK20 §2, Šik19 §3.1]. *v2 candidate:* exact PT + vertex-merging MIS [GeoTR], which needs reverse pdfs from the host.
- **Light tracing to the camera** [Šik19 §3.1].
- **Other emission guides, through the E interface:** Šik25 §3.2's 4D tree (the guide keeps each path's warped sample, keyed by `path`), LWPM usefulness [Grit18 eq. 11], automatic photon count [Šik25 eq. 26, Grit18 §5.3], and FG+'s GPU histogram guide (a light histogram, then a direction histogram per light, an exponential moving average, deterministic allocation by dispatch index and a pool of direction maps) [FG+ §4.1]. CK20's atlas (Q4) waits with them: the user moved every guiding structure beyond mr-sanders' to after v1 (§22). So does a forgetting update in `cskGuideUpdate`, as the FG+ study advised.
- **On the GPU:** PerQuery radii (Kern23 §3.2) and query-kNN (M6 candidate [Evan21, Zhu22]).
- **Further volume methods:** UPBP, progressive beam shrinking [PPB11], Corona's "short" camera beams (they report too little speed-up for the variance, Šik25 §4.1), and its voxel-grid visibility target, which belongs with Metropolis (M9).
- **Other families and features:** camera-path guiding (Open PGL), MNEE and SMS, out-of-core maps, and anisotropic photon differentials [Sch07] (an isotropic differential radius is already expressible as `Deposited`).
- **Real-time screen-space caustics** (photons splatted into image-space buffers and denoised). They share none of the library's structures.
- **Global photon maps with final gathering** [Jen01c §2.4]. The storage and `GatherKnn` would serve them, but v1 documents and tests caustics only.
- **Non-OptiX GPUs (DXR, Vulkan RT).** Open to a port after v1 (Q7); real-time hosts in shader languages are not a target (the user, 2026-12-07; §22). Kern23 and FG+ build the same design (procedural boxes and an inverse radius search) in DXR through Falcor, and the core is plain C++ with no OptiX types outside `csk::optix`, so a port would keep the same records and math. HLSL, GLSL and Slang cannot compile the core's C++17 headers, the `CSK_HD` kd walk's included, so until a port a DXR or Vulkan host reaches the library only through the CPU or a C++ device language (CUDA, or Q19's).

## 4. Integration boundary

### 4.1 Ownership

| Concern | Host | Library |
|---|---|---|
| Scene, rays, BSDF and phase, media, colour space, film, AOVs, loop, pass schedule | all of it | nothing |
| Random numbers | all of them | none (`Gather<K>` hashes a host seed, §6) |
| Emission | light points and directions, intensity, light powers | guide sampling and warp, cone aim, power scale and spread [CK20 §4.3] |
| Photon walk | tracing, adjoint scattering [Vea97], the first-hit test against `target`, deposits | constant-power roulette helper [Jen01c §2.1.2] |
| Records | payload layout and its validity (MRS already drops non-finite contributions where they form); weight, phase and medium functors | node; storage; deterministic block join; dropping records with non-finite positions |
| Lookup structures | optional `RTCDevice`; CUDA context, stream, OptiX context, allocator, SBT offset | kd-tree, radii, time widths, Embree beam BVH, OptiX GASs |
| Density estimation | BSDF for the picked or visited photon; query radius (footprint, pixel radius or ∞) | traversal, kernels, pick, gathers, beam geometry |
| Radius and iteration state | pass index; per-pixel SPPM state storage | schedules and update rules |
| Guiding | casters (id, bounding sphere), emitters (id, infinite flag), one prior weight per (light, caster) pair, tile resolution (default 16); credits | guide build from normalized priors, a helper for CK20's prior (eqs. 1–2 from Ω, pdf and weight), learning (eqs. 6–7), store and load, debug image |
| MIS | `pb` and `pl` from its own pdfs | eqs. 8–9, chain steps |
| Resources | budget, error and memory callbacks, thread cap | obeys them and reports |

### 4.2 API sketch (C++17)

The core and runtime as M3 ships them (M1b's, with M2's and M3's changes, §17, §20); `gather_ray` (M4) is still a plan.

```cpp
// ---- core: <causticskit/core.h>, header-only, CSK_HD, namespace csk { inline namespace vMAJ_MIN } (§7)
struct PhotonNode {                            // 24 B: a deposit as the library stores it, and a kd node (Q17)
    Vec3f pos; float radius;                   // public; radius from the policy
    float csk_reach; uint16_t csk_axis;        // the library's; a host never reads or writes them
    uint16_t host_bits;                        // free for the host (MRS: refracted, chain, backfacing)
};
struct PhotonTime { float t, h; };                                       // [CJ02]
template <class R> struct PhotonMapView { PhotonNode const* nodes; R const* records; PhotonTime const* times; uint32_t n; Vec3f lo, hi; uint16_t host_bits(uint32_t i) const; };  // records[i]: node i's payload; [lo, hi]: the deposits' box (§5)
struct Query { Vec3f x; float u; float r; float time; };                 // r > 0 clips each photon's radius: footprint or pixel radius
// every lookup below also takes an optional accept(i) candidate test last (§3.1)
struct Picked { uint32_t index; float scale; };                          // estimate = records[index].flux * scale
template <class R, class W> Picked pick(PhotonMapView<R> const&, Query const&, Kernel, W&& weight);  // weight(i) >= 0
template <class R, class V> void gather(PhotonMapView<R> const&, Query const&, Kernel, V&& visit);   // visit(i, kernel weight)
template <class R, class V> float gather_knn(PhotonMapView<R> const&, Query const&, uint32_t k, float r_max, HeapEntry* heap, V&& visit);  // visit(i, d2); returns r^2
struct RayQuery { Vec3f o, d; float t0, t1; float r0, dr; float time; };  // M4: query radius r0 + dr * t; inf: photon radius only
template <class R, class V> void gather_ray(PhotonMapView<R> const&, RayQuery const&, Kernel, V&& visit);  // M4: visit(i, t, k2d) [Jar08]
// walk.h (§4.5): roulette_survival [Jen01c §2.1.2], adjoint_shading_factor [Vea97 §5.3], adjoint_refraction_scale [Vea97 §5.2]

namespace guide {
struct Sample { uint32_t light, id, target; bool infinite; Vec2f u_point, u_dir; float density; };
Sample sample(GuideView const&, uint32_t path, Vec2f u_point, Vec2f u_dir);
struct Aim { Vec3f origin, dir; float power_scale, cone_radius, cone_spread; };
Aim aim(GuideView const&, Sample const&, Vec3f light_point);                   // Pairs, local light
Aim aim_infinite(GuideView const&, Sample const&, Vec3f dir, Vec3f scene_center, float scene_radius);  // disk over the caster
float ck20_prior(float omega, float p, float w);                               // [CK20 eqs. 1-2]
void credit(FeedbackView const&, Channel, uint32_t id, float w);               // 2^24 fixed point, clamped per credit; sums saturate (§6)
}
namespace mis {   // [CK20 eqs. 8-9]
float light_weight(float pb, float pl, int np = 16);
float photon_weight(float pb, float pl, int np = 16);
float pl(float light_pdf, float bsdf_pdf, bool bsdf_delta);
struct Chain;     // pb, length, caster; through, receiver, scatter, lit
}
namespace radius {
float global(float r0, float alpha, uint32_t pass, int dims = 2);              // [KZ11] recurrence, pass from 0
template <class S, class F = float> struct PixelState { F r, n; S tau; };   // F: the host's float (pbrt's Float)
template <class S, class F> void sppm_update(F& r, F& n, S& tau, uint32_t m, S const& phi, F alpha);  // pbrt's update in pbrt's order, on the host's own fields
template <class S, class F> void sppm_update(PixelState<S, F>&, uint32_t m, S const& phi, F alpha);  // phi: the sum of vp.beta * f * flux
}
namespace beam {   // geometry and kernel only; the host's functor applies medium, phase and MIS
struct Hit { Vec3f dir; float s, tc, d_cam, k, sin_theta; };
bool hit(Header const&, Query const&, Hit&);                                   // [Jar11 §7.3, CK20 §6.2.1]
float cull_distance(float sigma_cull, float u);                                // [CK20 §6.2.2]
}

// ---- runtime: <causticskit/causticskit.hpp>, RAII over the C ABI
csk::DeviceDesc dd = csk::DeviceDesc::defaults();
dd.threads = 0;  dd.memory_budget = budget;  dd.error = on_error;   // budget: CSK_MEMORY_BUDGET_AUTO by default (§7)
csk::Device dev(dd);
csk::Guide guide(dev);
guide.build(csk::GuideDesc::pairs(emitters, n_e, casters, n_c, priors));   // L*C weights, e.g. from csk::guide::ck20_prior; or GuideDesc::power(emitters, n_e, powers)
csk::PhotonPass<MyPhoton> pass(dev, capacity, timed);   // typed; capacity 0 (the default): from the budget (§7)
pass.block(b).push({pos}, rec, time);         // a block per thread at a time, flushed when destroyed; taken in block order; fails the pass if over capacity
csk::PhotonMap map(dev);
bool ok = map.build(pass, csk::Radius::knn(16));   // takes the deposits; on failure: error set, map empty
map.run_passes(pass, n, csk::Radius::per_query(), trace, use);   // or: trace, build and use over as many ranges as memory allows (§7)
csk::PhotonMapView<MyPhoton> v = map.view<MyPhoton>();
csk::CullMask cull(dev, r_max);               // [Kern23 §3.7]: cull.view().mark(x, r) at each lookup point, then store a photon only if keeps(x) (§5)
csk::BeamMap beams(dev);                      // library-owned RTCDevice by default; (dev, csk::BeamMapDesc) sets Embree's build quality and flags too
beams.build(beam_pass, max_radius);
beams.gather(query, visit);                   // CPU, any thread; visit(i, hit, kt) applies medium terms and credits
guide.update(k);                              // before photon pass k >= 1; t = 1/(k+1)

// ---- csk::gpu: <causticskit/causticskit_gpu.hpp>, target CausticsKit::gpu (optional, §6, §8)
csk::gpu::DeviceDesc gd;                      // fills OptiX 9's function table and ABI version where <optix.h> came first
gd.cuda_device = 0;  gd.stream = s;  gd.optix_context = octx;  gd.alloc = alloc;  gd.free = free;   // cuda_context: the host's CUcontext; NULL: the primary one
csk::gpu::Device gdev(dev, gd);               // a csk::Device; the parent is optional, and its budget pays for host staging
csk::gpu::MapDesc md;                         // IAS (default), a bare GAS under the host's own instances, or NONE: arrays for the kd walk
csk::gpu::PhotonMap gmap(gdev, md);  gmap.upload(map);     // skipped at the CPU map's generation
csk::gpu::BeamMap   gbeams(gdev);    gbeams.upload(beams);
csk::gpu::Guide     ggd(gdev);       ggd.upload(guide);   /* render */   ggd.collect(guide);   // collect: any thread, during rendering too
csk::gpu::Deposits<MyPhoton> dep(gdev, slots, timed);    // the host's programs: dep.slots().store(i, deposit, record, &time)
dep.compact(count);  dep.download(pass, block);          // stable [CUB]; download: the store back to the CPU, for a CPU map or timed deposits
map.build(pass, csk::Radius::knn(16), gdev);             // the CPU map, its Knn radii found on gdev (§29); what fails there is a warning, and the CPU finds them
gmap.build(dep, csk::Radius::knn(16));                   // or built on the device over the store, which it then empties: any policy of an untimed map, in kd order under NONE and for Knn (§6, §30)
csk::gpu::CullMask gcull(gdev, r_max);  gcull.clear();   // csk::CullMask's bits on the device: the host's programs mark and test gcull.view() (§5)
// launch params: gmap.photons<MyPhoton>() (csk::optix; an IAS or GAS map), gmap.view<MyPhoton>() (the kd walk; a NONE map), gbeams.view<MyBeam>(), ggd.view(), ggd.feedback(), gcull.view()

// ---- in the host's .cu module; the hit group is the instance's SBT offset (MapDesc, default 0) plus the ray's (Trace)
extern "C" __global__ void __intersection__csk_photon() { csk::optix::photon_intersection(params.photons, csk::Kernel::Cone, MyWeight{}); }
extern "C" __global__ void __anyhit__csk_photon()       { csk::optix::photon_anyhit(); }
// raygen or closest-hit: csk::Picked p = csk::optix::pick(params.photons, q, hero, MyWeight{}, {kPhotonHitGroup, 1, kMiss});
```

C ABI rules:
- Opaque, reference-counted handles (`cskRetain*`, `cskRelease*`); `cskXxxDescInit()`.
- Deposits cross `cskPassAppend` as arrays: headers (`CSKPhotonHeader` or `CSKBeamHeader`), the host's records as bytes of `record_bytes` each, and times.
- The C ABI covers the runtime only: builds, guides, memory, errors, and beam gathers, which run on the runtime's Embree BVH. Photon lookups, warps and MIS are C++17 templates in the core headers, so a host in C or another language can't query photons through the ABI. That is deliberate (the hot path must inline, on the CPU and in device code), and the plan no longer implies otherwise. Bindings get one non-inlined entry, `cskPhotonMapGather(map, query, kernel, visit, user)`, which is also what the fuzzers and the ABI tests call (M5).
- Calls return `bool` or a handle and set the device error; nothing throws across the boundary.
- `cskDeviceSupports(device, "beams" | "gpu" | "tbb")` reports what this build has, so one host source works against builds with features off; OSL's `RendererServices::supports` does this [OSL].
- Counters and timings (records, bytes against the budget, build seconds, failed passes) are read by name through one `cskDeviceGetStat`, as OSL exposes `stat:` attributes, so adding one never changes the ABI [OSL].
- Desc structs start with their own size, written by `cskXxxDescInit()`, so fields can be appended within a major version. This is a common C convention, not taken from the three projects, which use string-keyed attributes instead; those cost the host type safety for inputs it always sets.
- `CSK_VIEW_VERSION` is compiled into the host and checked at device creation.
- Two copies must coexist in one process (a renderer plugin inside a DCC that loads another renderer with another version). So symbols are hidden by default, and `CAUSTICSKIT_API_NAMESPACE` renames the C symbols and wraps the C++ namespace, as `EMBREE_API_NAMESPACE` and `OIDN_API_NAMESPACE` do [Emb, OIDN].
- Threading contract: appends, credits and lookups may come from any thread during rendering, and so may a GPU guide's `collect`, per device, as mr-sanders drains each accumulation. Builds, clears, updates, resets, stores, loads and GPU uploads run between passes only. Calls on one GPU object must not overlap; separate objects may be used from separate threads.

### 4.3 Example integration loop: CK20 hybrid on the CPU (MRS arithmetic order)

```cpp
for (uint32_t k = 0; renderer.more(); ++k) {                      // k: photon pass index
    if (k > 0) guide.update(k);                                   // fold pass k-1's credits, t = 1/(k+1)
    int64_t const n = host.photons_for_pass(k);                   // host schedule, capped by map capacity
    csk::PhotonPass<MyPhoton> photons(dev, n, timed);
    host.parallel_blocks(n, 4096, [&](uint32_t b, int64_t i0, int64_t i1) {
        auto out = photons.block(b);                              // block order: thread-count independent
        for (int64_t i = i0; i < i1; ++i) {
            Sampler s(k, i);                                      // host numbers (QMC, or a Metropolis chain)
            csk::guide::Sample g = csk::guide::sample(guide.view(), uint32_t(i), s.u2(), s.u2());
            csk::guide::Aim a = g.infinite
                ? csk::guide::aim_infinite(guide.view(), g, host.light_dir(g.light, g.u_point), scene_center, scene_radius)
                : csk::guide::aim(guide.view(), g, host.light_point(g.light, g.u_point));
            Rgb beta = (host.intensity(g.light, a) * a.power_scale) * (1.0f / n);
            host.walk_photon(a.origin, a.dir, beta, g, out);      // local lights: host offsets a.origin; rejects a first hit != g.target
        }
    });
    map.build(photons, csk::Radius::knn(16));                     // failed pass: map empty, PT weight 1
    auto const v = map.view<MyPhoton>();
    host.render_pass([&](Vertex const& vx, Rgb& L) {
        csk::Picked p = csk::pick(v, {vx.P, vx.u_pick, vx.footprint, vx.time},
                                  csk::Kernel::Cone, SeenLuminance{v, vx.hero});
        if (!p) return;
        MyPhoton const& r = v[p.index];
        float pb; Rgb f = host.bsdf_over_cos(vx, r.dir_in, pb);
        Rgb lc = r.flux * p.scale * f;
        L += vx.beta * csk::mis::photon_weight(pb, r.light_pdf) * lc;
        csk::guide::credit(guide.feedback(), csk::guide::Channel::Surface, r.guide, max(vx.beta) * lum(lc));
    });   // NEE and BSDF hits through casters: mis::light_weight(chain.pb, mis::pl(...))
}
```

SPPM as its own integrator (CPU, pbrt's conventions; the pbrt-v4 fork's three lookups follow these shapes). Photon storing:

```cpp
// per iteration: the host traces visible points (with NEE), marking each one's ball in a csk::CullMask,
// then Power-guided photons, depositing from bounce 1 those the mask keeps [Kern23 §3.7]
map.build(photons, csk::Radius::per_query());   // run_passes splits an iteration memory can't hold (§7); sums then span its ranges
auto const view = map.view<MyPhoton>();
parallel_for(pixels, [&](int i) {
    Rgb phi{};  uint32_t m = 0;   // a spectral host converts each photon to RGB in the sum (pbrt: ToOutputRGB)
    csk::gather(view, {vp[i].P, 0, px[i].r}, csk::Kernel::Uniform, [&](uint32_t j, float) {
        phi += to_rgb(vp[i].beta * host.bsdf(vp[i], view[j].dir_in) * view[j].flux);  ++m; });
    csk::radius::sppm_update(px[i].r, px[i].n, px[i].tau, m, phi, alpha);   // the host's own fields; alpha = 1: no shrinking
});
```

Classic, pbrt's own style: the visible points are the deposits.

```cpp
vps.block(tile).push({vp.P, px.r}, &px);                          // camera pass: each visible point at its pixel's radius
vp_map.build(vps, csk::Radius::deposited());
auto const vpv = vp_map.view<Pixel*>();
csk::gather(vpv, {x}, csk::Kernel::Uniform, [&](uint32_t k, float) {   // photon walk, each hit x from bounce 1: a point query
    Pixel& p = *vpv[k];  p.phi += to_rgb(p.vp.beta * host.bsdf(p.vp, wi) * beta);  ++p.m; });   // atomics, as pbrt's
// after the walk: the same sppm_update on each pixel's sums, which it then resets
```

### 4.4 Artist-facing controls

The library has no artist-facing knobs: Np = 16 and α = 2/3 are fixed defaults, available only through the developer API, in line with CK20's "no technical parameters".

| Control | Where |
|---|---|
| Caustics on/off; caster and light tags (CK20 two-click; MRS auto-detection) | host UI → caster and emitter lists |
| Photon density (CK20 §4.3's ρ; MRS exposes photons per sample, `photons_per_spp`) and per-pass cap | host schedule; the library derives capacity from the budget |
| Intensity multiplier; light and receiver subsets; reflective/refractive passes [Šik25 §3.4, MRS 7624379]; surface/volume passes (MRS only) | host (weights, deposit filter, payload bits) |
| Guide visibility image (CK20 Fig. 8) | library `guide.debug_image()` |

### 4.5 Convenience defaults

Generic doesn't have to mean more host code. Each extension point ships a default, so the simplest integration needs no custom types. A host overrides only what differs in its engine.
- **Records:** `csk::RgbPhoton` (direction, RGB flux, guide id, MIS pdf), `csk::SpectralPhoton<N>` (N samples and their wavelengths), and `csk::RgbBeam`. A host with one wavelength set per pass (pbrt-v4's `passLambda`) defines its own record, since `SpectralPhoton<N>`'s per-photon wavelengths, guide id and pdf are redundant there: the pbrt-v4 fork stores a direction and a spectrum, 28 B in a float build, where `SpectralPhoton<4>` takes 52 B.
- **Functors:**
  - `csk::Luminance{weights}` takes the host's RGB→Y weights, so the library still assumes no colour space.
  - `csk::HgMedium` covers beams in media with a constant HG phase.
  - Time weighting is built in.
- **Memory:** the budget is automatic: on the CPU max(RAM / 4, 1 GiB) on Linux and 1 GiB where this version doesn't read the RAM; a GPU device (M3) leaves itself room of its free memory less 256 MiB (§7). A pass created without a capacity, as `csk::PhotonPass` and `csk::BeamPass` are by default, derives one. A photon pass's leaves room for its build; a beam pass's leaves out Embree's BVH, so its build can fail with `CSK_ERROR_OUT_OF_MEMORY` (§7).
- **GPU:** ready-made intersection and any-hit bodies (§6), so an OptiX host adds a few one-line programs and an SBT record.
- **Examples:** `cskref` (CPU hybrid and SPPM), and pbrt-v4 (CPU and GPU) as a template for wavefront hosts.
- **Photon walk helpers.** The walk is where a path tracer that has never traced from lights spends most of its integration effort, and where it goes wrong without a crash. The library still traces nothing, but the core carries the two adjoint corrections as small functions, next to the roulette helper: the shading-normal factor [Vea97 §5.3; pbrt-v3 `bdpt.cpp` `CorrectShadingNormal`, from memory; pbrt-v4 no longer has it] and the radiance-only 1/η² scaling on refraction, which a photon must not apply [Vea97 §5.2; pbrt-v4 `bxdfs.cpp`, `if (mode == TransportMode::Radiance) ft /= Sqr(etap)`]. `cskref`'s walk is written to be copied: one function, about a page.
- **Host self-checks.** C2 (an IOR-1 caster changes nothing) and C3 (the hybrid equals path tracing under an area light and a glossy caster) need no reference renderer, so the integration guide gives them as the two scenes every new host renders first (§9).

### 4.6 Integration tiers

"Simple to use" is tested by how little a host writes to reach each tier. Each tier is a working renderer, documented as one page of the integration guide, and each has a `cskref` example that CI builds.

| Tier | Host adds | Gets |
|---|---|---|
| 1. Store and look up | deposit `csk::RgbPhoton`s from its light tracer; `map.build`; one `csk::gather` or `csk::pick` at camera vertices; suppress its own caustic paths | a Jensen caustic map or PPM with `Power` emission and library defaults |
| 2. Progressive | a pass loop and `Radius::global` or `radius::sppm_update` | consistent PPM/SPPM |
| 3. Guided | caster and emitter lists, pair priors, `guide::sample`/`aim`, `credit`, `update` | CK20 photon guiding |
| 4. Hybrid | `pb`, `pl` and the chain in its path tracer | CK20 approximate MIS with path tracing |
| 5. Extras | beams functor; timed deposits; `csk::gpu` and one-line OptiX programs | volumes, motion blur, GPU |

A tier whose example needs a custom record, functor or allocator fails this test and is an API bug.

## 5. CPU design

- **Photon map.** An MRS variant of Jensen's balanced kd-tree [Jen01 §6.3]: the median sits in the middle of an implicit range, leaves hold at most 8 photons, and per-node reach allows variable-radius inverse search. Revision 3 called reach unsourced; it is the scalar form of Jar08's Algorithm 1, which reuses the photon kd-tree as a bounding-box hierarchy over the photon discs. The 8-photon leaves remain unsourced (MRS). It also supports query-kNN by max-heap [Jen01c §2.3.4].
  - The walk is `CSK_HD` (Q19): a bounded stack and no host-only code, as it was in MRS before 21a7dd4. A GPU host can then look photons up from any kernel with no ray-tracing pipeline, at the cost MRS measured when it moved to the GAS (§6).
  - **Root box (0.2).** A build keeps its deposits' bounding box, and every lookup starts its walk at the query's per-axis distance to it (Arya & Mount 1993; ANN 1.1.2 `annBoxDistance`; nanoflann `computeInitialDistances`). A query out of the root's reach ends at once, as pbrt rejects a photon outside its visible points' grid [pbrt-v3 §16.2.6]. `PhotonMap::view()` and the runtime's `cskPhotonMapGather` fill it, and a C host reads it with `cskPhotonMapGetBounds`. About 61% of the classic style's point queries in pbrt-v4's caustic-prism end there.
  - **Walk cuts (0.2).** A node and its far side are pushed only if the node's plane is within its range's reach (nanoflann `searchLevel`), and the near side is walked next without a push (pbrt-v4 `aggregates.cpp:558-567`). The accepted photons and their order are unchanged; the bench's queries over pbrt-v4's dumped SPPM iterations took 0.44-0.56 of their time.
  - **Build grain (0.2).** Split levels run until subtrees hold fewer than 2^10 deposits (`kTreeTask`), and one task builds each subtree, gathers its payload and, but for Knn, computes its reach. 2^10 is the least grain whose tasks meet oneTBB's minimum of 100k cycles, timed on new deposits every build (2^11 tied on the bench). Ranges of 2^17 deposits or more in the top two levels are split by all threads [Wald14 §5.2.2]: Floyd & Rivest's selection (CACM 1975, Algorithm 489) and a prefix-sum scatter (Blelloch 1990) over fixed chunks, so the map is bitwise the same for any thread count. Knn keeps MRS's serial splits, for M2's parity.
  - Hash grids are rejected because a grid sizes or searches its cells by one radius, the largest [HJ10; Mara13 Listing 3] or a global one [Dav14 §6.1, SmallVCM]. pbrt-v4's SPPM grid shows the cost with per-pixel radii. It adds each visible point to every cell its ball overlaps and sizes the cells by the largest radius [pbrt3 §16.2.5, pbrt4], which pixels that see no photons keep at r0 while lit pixels' radii shrink to 0.28-0.58 r0. Over M1b's five configurations it checked 5.6-29 visible points per credited pair (`--stats`), where reach prunes by each range's own radii. The in-situ timings are in the fork's CAUSTICSKIT.md.
  - `gather_ray` (volume points) walks the same tree, pruning a range by its distance to the ray segment against reach instead of its distance to a point. Corona keeps volume photons in a separate kd-tree tuned for conical queries [Šik25 §4.2], and Jar08 §4 does the same thing this walk does: per-photon kNN radii, and the kd-tree reused as the hierarchy the ray traverses. So the walk is the sourced choice and no Embree BVH over photon spheres is planned. Jar08 stores a box per node where MRS stores a scalar reach; boxes prune a ray query more tightly, and M4 measures whether that is worth 24 B a node on the volume map only.
  - **M6 candidates for the tree**, each adopted only on a measured win: the leaf size (8, unsourced MRS; nanoflann's default `leaf_max_size` is 10) as a per-map setting that defaults to 8, for MRS parity (gated in M1b, where its trigger did not fire; since revision 13 `gather` scans ranges of 16 and the Knn radius stage ranges of 32 on the leaf-8 tree, §23); per-node boxes for point and ball queries too [Jar08 Alg. 1]; sliding-midpoint splits (nanoflann 1.4.2 `middleSplit_`; M1b's plan also cites Havran et al. 2005, not re-read), which need child links, since the implicit layout splits at the median.
- **Photon culling (M1b)** [Kern23 §3.7]. `csk::CullMask` (`cull.h`, `CSK_HD`) holds a bit per hash cell, 2^22 cells, marked around each point where photons will be collected, so a pass stores only the photons some lookup can reach. Collisions keep extra photons and never lose one. It is valid only where those points are known before the photons are stored (SPPM's visible points, not a path tracer's later vertices), never as a frustum cull, and only for radii the stored set does not set (not Knn). It is a hash grid, but a conservative filter, not a lookup. `csk::CullMask`'s bits are in host memory and `csk::gpu::CullMask`'s on the device (M6), where the same `CSK_HD` view marks and tests in the host's device code, as Kern23's own passes do.
- **Radii.**
  - `Knn`: distance to the Np-th neighbour [Jar08 §4, BMP77, Sil86 §2.6], capped at the scene radius. Jar08's cheaper pilot (search m < Np photons, scale by ∛(Np/m) in a volume) is an M6 candidate for build time.
  - `Deposited`: nothing to compute; the build only reads radii to set reach.
  - Time widths as in §3.3.
  - `Global`: r_i from the KZ11 recurrence. (SmallVCM's closed form r₁·i^((α−1)/2) has the same rate but a different constant: the recurrence tends to r₁·i^((α−1)/2)/√Γ(1+α), about 1.05× at α = 2/3.)
- **Beams.** A BVH of the library's own from Embree 4's builder (`rtcBuildBVH`): nodes of eight boxes and leaves of up to eight beams side by side, as Embree's BVH8 and its leaves are laid out, walked on Embree's SIMD types (next item) four lanes a test at SSE2 or NEON and eight from AVX, which a CPU of x86-64-v3 gets on Linux whatever the library's flags (§25). A lane is `beam::hit`'s floats, and the walk hands each hit to the host's `visit_fn`. A timed pass also builds an Embree scene of user geometry, on which `rtcPointQuery` finds time neighbours, and frees it once the widths are set [Emb, MRS]. Until revision 14 that scene was the gather's BVH too: `rtcIntersect1` ran the library's callback a candidate (§24).
  - The RTCDevice is library-owned by default, so its memory monitor enforces the budget (Embree allows one monitor per device). A host may pass its own device if its monitor accounts for the library's allocations.
- **SIMD (M6, measured).** Per-ISA leaf kernels (8 distances and kernel weights) on Embree's SIMD library (`vfloat<N>`, `Vec3<vfloat<N>>`; Q23), vendored from a pinned Embree release (CI's Windows job takes 4.4.1) as Open PGL vendors it in `third-party/embreeSrc/common/{simd,sys,math}`: only the files the kernel needs, Intel's Apache-2.0 headers unmodified, with Embree's LICENSE.txt and a third-party notice like Open PGL's `third-party-programs-Embree.txt` [PGL, Emb]. The kernel follows Open PGL's `openpgl/spatial/KNN.h`: a `Vec3<vfloat<8>>` block of points, `dot(d, d)` distances, and `select` masking invalid ids to +∞. Not MRS `simd.h`. The beam gather is the first code on it (revision 14, §24): `third-party/embree` holds the headers of `common/simd` of v4.4.1 and the five of `common/math` and `common/sys` they include, with Embree's `LICENSE.txt` and an entry in `NOTICE`, compiled at the library's own instruction set, and on ELF x86-64 a second time for x86-64-v3, which a device picks by its CPU (revision 15, §25).
  - CPU only and internal: `CSK_HD` code and the public `math.h` stay as they are, as Open PGL's public API keeps its own POD types and `embree::` internal.
  - Embree's inline code lives in `namespace embree`, so a host that compiles its own Embree `common/` (mr-sanders will) must not get a second copy in its translation units: the vendored headers stay out of host-visible headers, or a host with Embree's source tree supplies `common/`. Installed Embree packages don't ship `common/`, so the vendored copy is the default.
  - M1b measured the trigger in pbrt-v4: leaf distance tests took at most 0.8% of an SPPM iteration (cornell-glossy 512²: 1.5 of about 180 ms), so the SIMD item did not run.
  - Builds use a fixed reduction order and `-ffp-contract=off`; the reservoir update stays scalar, so results are ISA-independent.
  - Dispatch must work on every supported platform. MRS `IsaDispatch.cmake` relies on `IsaPrivatize`, which renames ELF symbols with objcopy and so exists on Linux only; a library shipped on Windows and macOS can't depend on it. If SIMD wins in M6, the kernels are compiled once per ISA into per-ISA namespaces and selected at device creation, as Embree and Open PGL do (Open PGL: SSE4, AVX2, AVX-512, NEON, NEON2X) [Wald14, PGL]. Lookups inlined into the host from the core headers use the host's own compile flags. Revision 15 dispatches on ELF x86-64 alone, with a copy of `IsaPrivatize` (plan-m6's D4): namespaces of the kernel's don't rename the inline functions of the headers it shares with the rest of the runtime, and the link keeps one copy of each (§25). Revision 16 adds Mach-O x86-64, where the build renames nothing and checks instead, every time, that nothing is left to share; with MSVC no object passes that check, so Windows has no variant, and what could give it one is the user's to choose (§26). Revision 17 builds the first of those ways, §25's renaming on COFF by LLVM's objcopy, on a branch of its own (§27).
  - SoA leaf blocks of 8 [Wald14] are a separate M6 experiment.
- **Floating-point mode.** mr-sanders sets FTZ/DAZ on every TBB worker with an observer, and `PhotonMap::build` inherits it. A library arena or a host dispatcher doesn't. Runtime tasks therefore set FTZ/DAZ on entry and restore the caller's mode on exit, so a build doesn't depend on who schedules it; Embree asks hosts for the same mode [Emb]. Embree's builder runs in its caller's mode (`rtcBuildBVH`; `rtcCommitScene` sets FTZ/DAZ itself), so the beam BVH's build hands its task's mode to the builder's tasks with a TBB context, as `rtcCommitScene` does (§24). A `HOST` runtime links oneTBB for that alone where its Embree is a TBB one and CMake finds oneTBB; a runtime that links none can't, and a TBB Embree's workers then keep the mode the host's TBB gave them. Core-header lookups run in the calling thread's mode, which the host owns.
- **Threads.**
  - Builds call one internal `parallel_for`. By default it runs in a library-owned `tbb::task_arena` with no `global_control` [PGLfork row 1].
  - A host with its own job system passes a dispatcher callback instead, the PhysX `PxCpuDispatcher` and Jolt `JobSystem` pattern [Tasking]. Results don't depend on the scheduler, because builds take blocks in block order.
  - Lookups are `const`; credits are relaxed atomics (§6 Feedback).

## 6. GPU design (OptiX)

- **Device code** is the core headers, compiled by the host's nvcc or clang-CUDA (MRS uses both; CI compiles both). There are no library PTX or OptiX-IR modules.
- **Photon lookups.**
  - Inverse radius search [Evan21, Kern23, MRS `shade.cu`], with box radius = photon radius (`Knn` or `Global`). The build sets `REQUIRE_SINGLE_ANYHIT_CALL`.
  - A lookup traces a ray of length `FLT_MIN`. The intersection program tests the kernel and reports kernel × host weight; the any-hit program updates the pick reservoir and ignores the hit.
  - `PerQuery` isn't offered: Kern23 §3.2 notes the boxes would need the global maximum of the per-pixel radii. Our reasoning, not Kern's, for why that is too costly: the maximum never shrinks, because pixels that see no photons keep their initial radius. A `PerQuery` map uploads only with `CSK_GPU_ACCEL_NONE`, for the kd walk (Q19).
- **SPPM's two styles (M7), decided by the user on 2026-12-05.** M7 offers both on the GPU, as M1b does on the CPU, behind the pbrt-v4 fork's same `"string lookup"` switch. Each style takes one of the two lookup routes below (wavefront hosts), chosen by M7's measurement. Both styles can use ray-tracing hardware:
  - Classic: a GAS over the visible points' AABBs at their exact per-pixel radii, which each photon hit queries with a zero-length ray (inverse search [Evan21 §3.2, Alg. 1, which bounds every element by the largest query radius]). Here the radius belongs to the stored visible point, so no global maximum is needed (our derivation).
  - Photon storing: a photon's box must cover every pixel radius that may gather it, so it needs a global or maximum radius [Kern23 §3.2]. That is why `PerQuery` stays off the GAS (above).
- **`Gather<K>`** follows Kern23 §3.8. Each insert's randomness is a counter-based hash [JO20] of a host seed and the insert count. It is deterministic, and it is the library's only random source.
- **Beams** are gathered on the GPU, traced on the CPU in v1. The library body (`beam::hit`) takes the query and accumulator by argument. The host keeps its programs (MRS has three: uniform windows from its own storage, the same with the refracted-AOV split, and varying windows by pointer, which call its medium sampler) and applies medium, phase and MIS in its functor, as MRS does.
- **Builds.**
  - Sized with `optixAccelComputeMemoryUsage`, counting temporary, output and compacted buffers at their peak.
  - Options identical to MRS `BoxAccel`: `PREFER_FAST_BUILD`, compaction, and an optional identity IAS whose SBT offset (default 0) OptiX adds to the ray's. A bare GAS goes under the host's own instances.
  - Device memory comes through the host allocator and counts against the GPU device's budget; host staging counts against its parent's.
- **Device-traced photons.**
  - The host's programs call `guide::sample`/`aim` and roulette, and write records into a slot buffer.
  - `csk::gpu::Deposits` compacts with a stable select [CUB], so order equals photon index.
  - `gpu::PhotonMap::build(Deposits, Radius)` builds the map on the device over a copy of the compacted store, which it then empties, keeping its memory, as the CPU's build takes its pass, and nothing is downloaded; `build(DepositArrays, Radius)` copies arrays the host holds. This is Kern23's pipeline (§3.5–3.6), and the PPM flavour would otherwise be slower than the paper it cites. The user's decision of 2026-12-08: before V1, photons do not leave the device. The API must not assume a CPU map exists: `upload(map)` is one path, not the only one.
  - With `Global` or `Deposited` radii under an IAS or GAS no order is needed: the map keeps the store's and serves `csk::optix`'s programs.
  - Under NONE, and for `Knn`'s radii, the deposits are put in the CPU build's kd order on the device (§30), so the kd walk and the Knn stage's kernel (§29) run over it, and `PerQuery` radii are taken under NONE as an upload takes them.
  - What still crosses to the host: timed deposits, whose time widths no kernel finds, `Knn` of more than 64 neighbours, and a host that wants the CPU's map as well (mr-sanders' CPU workers). For those the store is downloaded, the CPU builds, with its Knn radii found on the device (`cskPhotonMapBuildWith`, §29), and the map is uploaded.
- **Wavefront hosts.** A renderer that shades in plain CUDA kernels and uses OptiX only to intersect (pbrt-v4's GPU path: every `optixTrace` sits in a raygen that drains a queue) can't call `csk::optix::pick` from its shading kernel. It has two routes, and the integration guide shows both on pbrt-v4:
  - a lookup queue drained by one more raygen, with the library's bodies in its hit group;
  - the `CSK_HD` kd walk (§5, Q19) called inline, with no pipeline change.
- **Feedback.** u64 fixed point (2^24 scale, 1e6 clamp), added with relaxed atomic adds that saturate at 2^64 − 1; `collect()` adds in integers the same way, so order doesn't matter. A cell reaches 2^64 − 1 only after about 10^6 maximal credits between updates, where MRS's plain `atomicAdd` wraps. The add is MRS's with Linux `refcount_t`'s fix-up, not a compare-and-swap loop: an add that wraps stores 2^64 − 1 after it (Linux v6.12 `include/linux/refcount.h`, "Saturation semantics"), so a cell ends at min(sum, 2^64 − 1) in any order. Adopted in M5 (§19), because its cost is within noise on GH10's credit pattern (CPU 0.98x, GPU 1.00x).
- **Host pipeline requirements:**
  - `usesPrimitiveTypeFlags` includes custom primitives.
  - The traversable graph flags allow a bare GAS or single-level instancing.
  - Identity instance.
  - A miss index is passed in.
  - `maxTraceDepth` ≥ 2 if the lookup is called from closest-hit. The lookups use `optixTrace`, which a direct callable can't call [OptiX §15.1; `optix_device.h`]. `optixTraverse` can be called there and runs the intersection and any-hit programs without closest-hit or miss, so a variant on it would serve hosts that shade in direct callables: noted, not built.
  - Payload: `Pick` 6 (sum, u, index, r, time, plus a `uint32_t` host word for the weight functor, e.g. the hero channel), or 7 with any other host type, whose address takes words 5-6; `Gather` 2, the address of its query and visitor (`KList<K>` included, Q26; a K + 5 register body is M6's); beam sum 6 (+2 for an AOV pointer), varying beam 2; 1 attribute; payload types declared if the host uses them.
  - CUB kernels built for the host's architecture list.
  - Optional bound value for "no photons" (MRS 4cf0b4c).
- **Multi-GPU and xpu.** Each pass builds one CPU map and one `gpu::PhotonMap` per device, tagged with a generation. A device build builds over its own device's store only; building on several GPUs from one store is deferred, with no MRS user (plan-m3 §1.4).
- **Shared between CPU and GPU:** photon node, kernels, pick and K-list updates, MIS, emission and aim, credit quantization, beam geometry, time kernel and radius rules. **Specific to each device:** traversal, builds, memory and compaction.

## 7. Memory, threads, errors, ABI, determinism

**Memory: bounded and degrading, never truncating.**
- The budget, `CSKDeviceDesc.memory_budget` in bytes, is automatic by default (`CSK_MEMORY_BUDGET_AUTO`, OIDN's `maxMemoryMB` −1 [OIDN]); 0 is unlimited.
  - CPU: max(physical RAM / 4, 1 GiB), MRS's budget for a lens-effects transform (`post/lens_effects.cpp` `transform_budget_bytes`), with RAM read by MRS `core/sys_info.cpp`. That reads Linux's `/proc/meminfo` only, so other platforms get 1 GiB until they have a reader.
  - GPU devices (M3): the free memory `cudaMemGetInfo` reports, less 256 MiB (MRS `gpu/device.h` `kMemoryReserve`), plus what the device holds, so that its room is the free memory less 256 MiB.
  - The host may change it from any thread at any time, as OIIO's `max_memory_MB` attribute [OIIO]: `cskDeviceSetMemoryBudget` applies to later reservations. Bytes already held stay held, and above the budget every reservation is refused until releases bring them under. The stat `memory.budget` reports it.
- The budget counts:
  - records and times;
  - build peaks (CPU measured; GPU via `optixAccelComputeMemoryUsage`);
  - GPU deposit and compaction slots: 2 × record + 1 flag byte + the select's 4 B index per slot (117 B for a 56 B record, with the store's default capacity of one wave), plus 16 B when timed and the CUB scratch. The index is the kept slots' list, from which one kernel copies records of any size into the store. MRS's 225 B per slot (ec10db5), which selects its typed 56 B photon directly, also holds its 112 B `PhotonPath` walk state, which is the host's to count;
  - beams by segment count;
  - guide cells: L·C·256 × ~45 B on the host, plus the table and feedback copies on each GPU.
- Capacity is expressed in deposit records, because SPPM and global maps deposit at every bounce.
- Beams: capacity is counted in segments, and a pass over it fails (contract below). v1 keeps MRS's p_beam rule, so M2 stays bitwise. Choosing p_beam from the previous pass's segments per beam photon, so the expected count fits, is an M6 change.
- **Capacity from the budget.** A pass created with capacity 0 gets one at `cskNewPass`, once: the budget's headroom then (budget − `memory.bytes`) over 3d bytes, where d = h + r + 8t is a deposit's bytes (header h = 24 B, a beam's 32 B; record r; t = 1 when timed). It is at most 2^32 − 1, the most deposits a build takes (`CSKPassImpl::take`), so a pass filled to it can build. `cskPassCapacity` reports it, and `INT64_MAX` under an unlimited budget; a later budget change leaves it as it is. 3d is the most a deposit holds from its append to the end of a photon build of n deposits:
  - the pass: each append holds its deposits behind a 16 B header, rounded to 8 B, so under 2d, and under 1.003d at `csk::PhotonPass`'s batches of 256 (d ≥ 24 B). The device is charged as each append is held, so a memory callback runs once an append. The appends lie in chunks of 32 MiB, freed whole once the build that takes them has read them, region allocation [Hanson 1990; Gay & Aiken 1998] as Embree's `FastAllocator` holds a BVH's nodes. 32 MiB is glibc's largest dynamic mmap threshold (`DEFAULT_MMAP_THRESHOLD_MAX` [malloc.c; mallopt(3)]), so glibc maps a chunk and unmaps it whole, and no deposit lies in a tracing thread's arena, which returns pages only from its top (`heap_trim` [arena.c]). Where the budget's headroom is smaller, a chunk holds only it, since Windows commits a live chunk whole, as Linux does without overcommit. A pass keeps the chunk it filled last for its next fill, uncounted, as Embree's `FastAllocator::reset` keeps its blocks: at most 32 MiB, resident where it was filled, and freed with the pass, so a pass refilled every iteration (pbrt-v4's SPPM) writes pages it has rather than new ones the kernel must zero. mr-sanders makes a new pass each photon pass, so every chunk page is new and its tracing threads zeroed them together: water-caustic's system time rose 0.67 s (1.3% of its passes) over the arena storage, its wall and CPU time not slower, and its peak RSS fell to 16-18% below main's (M2, `migration/mr-sanders/M2-REPORT.md`). Where transparent huge pages are in effect, a claim therefore faults its chunk's pages in up to the next 2 MiB boundary while it holds the pass's lock (`MADV_POPULATE_WRITE` [madvise(2)]), so one thread zeroes at a time; with the build reading the pass in place (next item), water-caustic's system time is below the arena storage's (D4, §20);
  - the photon build reads the pass in place (`CSKPassImpl::Taken::index`), through a run table of 12 B an append and 4 B every 256 deposits, and makes its map beside it: the nodes (24 B), the wide splits' buffers (under 1 B a deposit; their scratch is the pass's headers, copied) and the gathered records and times, so the pass, the table and max(d, 25) B a deposit, under 3d. Where the table would not fit in 3d (one-deposit appends of d = 24–30, 33 or 34 B, and passes of a few deposits), the pass is first copied into one run and freed, as a join: the pass plus its copy, so under 3d. A beam build joins the pass: the pass plus its copy;
  - Knn's per-task scratch comes on top of the map once the pass is freed: 4·min(knn + 1, n) B, and for timed deposits 32·min(max(2knn, ∛n) + 1, n) B and a flag byte per deposit. A build runs at most ⌈n/1024⌉ tasks, so the scratch fits in what the build leaves while knn ≤ 6143 untimed and knn ≤ 503 timed (below 10^9 timed deposits). The tightest case is 1025 timed deposits with no record, on two tasks.
  - The pass refilled beside the map it built fits too: the map holds d and the pass under 2d a deposit.
  - Measured with the device's memory callback (tests `PhotonMapBudget.*`): one deposit an append peaks at its gather, at 0.76–0.96 of the budget (d + 16 rounded to 8, the table's 12 B and d again, over 3d), or at its copy where the table does not fit (d of 24 and 28 B: 0.89 and 0.91); blocks of 1000 deposits peak at 0.67, at the gather; timed Knn with knn 500 at 1025 deposits on two concurrent tasks peaks at 0.995, and knn 504 fails there.
  - Not set aside: memory the device takes after `cskNewPass`, Knn's scratch past those knn, and a beam map's BVH and time widths. A timed beam build's time widths take a flag byte a beam and 20M + 12 B a task of 1024 beams (M = max(2·np, ∛(timed beams)) neighbours).
  - So the derived capacity does not cover beam builds, at any record size. Embree's monitor charges the BVH while it builds, and its bytes aren't known in advance: they depend on the beams' geometry and count and on the build quality. After the join the map holds d a beam and leaves 2d to the BVH, so a beam pass filled to its derived capacity can fail its build with `CSK_ERROR_OUT_OF_MEMORY`, `csk::RgbBeam`'s included. Single geometries, as examples and not bounds (the device's memory callback, `out/m6/BM/beambytes-bm2.txt` and `beamcap-bm2.txt`; revision 14's BVH, §24, beside the Embree scene it replaced, measured by the same tools):
    - 2·10^4 and 1.5·10^6 `RgbBeam`s (d = 64 B) at random in a unit cube, of lengths 0.01 and 1 and radii 0.001 and 0.05: the BVH keeps 59–64 B a beam and its build peaks at 91–96 B at `RTC_BUILD_QUALITY_MEDIUM` and `HIGH` (MRS's, the default), where the scene kept 70–80 B and peaked at 102–112 B. At `LOW` it keeps 87–95 B and peaks at 119–127 B, where the scene kept 25–34 B and peaked at 64–66 B: Embree's Morton builder fills a leaf of eight with 5.5 beams where its SAH fills 6.6, and keeps 16 B a beam of its own arrays until the BVH is released. So `LOW` buys a shorter build, not memory: in `csk_bench` it takes 0.11–0.21 of the scene's `LOW` build, and 0.18–0.21 of the BVH's own `MEDIUM` build on one thread and 0.52–0.65 on all (§24).
    - Passes of these beams filled to their derived capacity, at budgets of 2, 16, 64 and 256 MiB, build at `MEDIUM` and `HIGH` at 0.81–0.86 of the budget (the scene's at 0.87–0.97, and one of the eight failed). At `LOW` six of the eight build, at 0.96–1.00, and two fail (the scene's all built, at 0.67–0.68). With no record (d = 32 B) every pass fails at every quality (the scene's built three of the eight at `LOW`).
  - Open, for the user: whether a beam pass's derivation adds a BVH term for its build quality, or takes a larger factor than 3.
- **A GPU map's limit.** A GPU map with an acceleration structure holds fewer deposits than a build takes, OptiX's primitives per GAS (2^29 [OptiX §12], read from the device at its creation): past them its upload or device build fails with `CSK_ERROR_CAPACITY` and is not split into several GASs.
- **Failure contract.** A pass that would exceed capacity or memory fails as a whole; truncating would bias the image and depend on the schedule. The library reports the error, and the host then:
  - in the hybrid, renders the pass without photons or beams (MIS gives PT weight 1 through MRS `caustic_held`);
  - in a standalone flavour, doesn't count the pass (N_p, pass index and SPPM iteration stay put), or, after `CSK_ERROR_CAPACITY`, retries with n × capacity/needed. Capacity is min(`cskPassCapacity`, 2^32 − 1), since a build takes at most 2^32 − 1 deposits, and needed counts the deposits the host offered.
    - After `CSK_ERROR_OUT_OF_MEMORY` the budget, not the capacity, stopped the pass, so that factor doesn't shrink it to fit (it is ≥ 1 when needed ≤ capacity): the host doesn't count the pass.
    - A retry in a reused pass keeps its capacity; a new pass derives its own from the headroom at its creation. A derived capacity of 0 means there was no headroom, so a retry is pointless.
    - A photon pass with a derived capacity sets its build's room aside, so it fails on capacity before the budget refuses it, unless the device took memory after the pass's creation, the budget was lowered, or Knn's scratch passes the knn above. A beam pass's derived capacity leaves its BVH and time widths out (above).
    - The fallback needs no count: halve. `run_passes` (`cskPhotonMapRunPasses`, M1b) traces, builds and uses an iteration's photons in as many ranges as memory allows, retrying a range whose build fails on capacity or memory over its first half, which the pass keeps for later runs, so a host writes no retry loop. A Knn run is one build, never split, since its radii depend on the stored set. A failure the run recovers from reaches the error callback as a warning.
- An over-budget guide is refused and the host falls back to `Power` (Q4).

**Errors.**
- Codes and messages plus a callback [Emb, OIDN], with a severity (error, warning, info) so the host can route them to its log; OIIO's `ErrorHandler` has the same categories [OIIO].
- Inputs are validated at the boundary.
- Fixed-point credits are clamped per credit (§6 Feedback).
- Device code never traps: non-finite values become 0, and stacks are bounded (kd depth ≤ 32).

**API and ABI.**
- SemVer, staying at 0.x until M7.
- M1 shipped 0.1. M1b made 0.2, a minor bump under the rules below, because `PhotonMapView` gained its box and so changed its layout: `csk::v0_2`, `libcausticskit.so.0.2`, and `find_package(CausticsKit 0.2)`, which accepts 0.2.x only (SameMinorVersion). Hosts rebuild against it. `CSKPhotonMapData` is unchanged: the box comes through the additive `cskPhotonMapGetBounds`. 0.2 has no tag (M3 tags v0.3), so M2 changed it again without a bump: the beam header (`beam::Header`, `CSKBeamHeader`) gains 16 host bits (28 to 32 B), and `CSK_VIEW_VERSION` goes from 1 to 2, so a host built against M1b's 0.2 is refused at device creation. M3 makes 0.3, its milestone's version (§11): `csk::v0_3`, `libcausticskit.so.0.3` and `find_package(CausticsKit 0.3)`. Its Q17 takes `CSK_VIEW_VERSION` to 3: `optix::Photons<R>` holds one array where it held two, and `CSKGpuPhotonMapData` gains `photons`. The tag, v0.3, followed an all-platforms run (§22). M4 makes 0.4 (§11, Q29): `csk::v0_4`, `libcausticskit.so.0.4` and `find_package(CausticsKit 0.4)`, with no layout changed, so `CSK_VIEW_VERSION` stays 3.
- The C ABI is stable within a major version, with `abidiff` in CI from 1.0.
- Version rules as OpenImageIO states them [OIIO `oiioversion.h`]: a major version may break source, a minor version keeps source but may break ABI, a patch keeps both. As OIIO's, they bind released versions only: the development branch between tags guarantees nothing, and `CSK_VIEW_VERSION` tells its view layouts apart.
- Core headers live in `csk::vMAJ_MIN`, an inline namespace named after the minor version, as OIIO (`v3_2`) and MaterialX (`MaterialX_v1_39_5`) do. The core is inline code, so two versions linked into one binary would otherwise have their functions silently merged by the linker; `inline namespace v1` for a whole major version was too coarse. `static_assert`s on the headers and the view-version check stay.
- `CSK_VERSION_GREATER_EQUAL(maj, min, patch)` for host code that spans versions; `CSK_DEPRECATED("...")` on anything being retired, kept for one minor version, with `CSK_DISABLE_DEPRECATED` to compile without it [OIIO].

**Determinism, scoped.**
- **CPU:** bitwise identical for any thread count and any ISA variant, for everything the runtime compiles (builds, radii, guide updates). Core-header lookups are compiled by the host, so their bits follow the host's flags: a host built with `-ffast-math` or FMA contraction gets its own, still run-to-run stable, results. The guarantee is stated that way in the documentation.
- **Single GPU:** bitwise identical run to run is a *tested* property, not a guarantee; OptiX documents neither build determinism nor any-hit order.
- **xpu and heterogeneous multi-GPU:** statistical only. Which device renders a pixel depends on timing, and guide credits follow that split (MRS ec10db5, 38805f4).

## 8. Build, packaging, dependencies, license

- **Toolchain.** CMake ≥ 3.25. The library builds as C++20 (GCC 11+, Clang 14+, MSVC 2022). Public headers are C++17 and the C API is C99 (Q2).
- **Dependencies.**
  - oneTBB is the default tasking backend. `CAUSTICSKIT_TASKING=TBB|HOST` lets a build drop TBB when the host always supplies its dispatcher (§5).
  - Required when `CAUSTICSKIT_ENABLE_BEAMS` (default ON): Embree 4 (Q6).
  - Optional (`CAUSTICSKIT_ENABLE_GPU`): CUDA ≥ 12 and OptiX 7.1 or later headers, the host's (`CAUSTICSKIT_OPTIX_INCLUDE`) or NVIDIA/optix-dev v9.1.0's, fetched, not vendored. They compile the GPU runtime into the one runtime library and provide `CausticsKit::gpu`; without them every GPU entry point fails with `CSK_ERROR_UNSUPPORTED`.
  - Tests: GoogleTest and google-benchmark, fetched.
- **Targets.** `CausticsKit::core` (INTERFACE), `::runtime` (shared or static) and `::gpu`, an INTERFACE target that adds the shared CUDA runtime to `::runtime`, and in a build tree the OptiX headers. Install exports a CMake package config with a version file; FetchContent and `add_subdirectory` also work.
- **CI.**
  - GitHub Actions for correctness only: Linux with GCC and Clang, Windows with MSVC, macOS arm64, a CUDA compile job for both compilers, and ASan, UBSan and TSan.
  - Performance and GPU tests run on fixed local machines: the RTX 4070 laptop and, for multi-GPU, a second local GPU.
- **License.** Dual Apache-2.0 OR MIT (Q1), with DCO sign-off; contributions come in under both. OptiX headers are fetched, never redistributed.
- **Closed-source use is a requirement:**
  - **Obligations.** Under either license, a closed renderer can embed, modify and ship the library without releasing its own source. It keeps the copyright and license text, plus the NOTICE file if it chooses Apache.
  - **No copyleft dependency, ever.** TBB and Embree are Apache-2.0. CUDA and OptiX are under NVIDIA's terms, fetched by the host's build, and closed renderers already ship with them. GoogleTest and google-benchmark are used only in tests. Any new dependency needs a permissive license.
  - **Provenance.** Code moved from mr-sanders carries no third-party notices (checked 2026-12-01; its pbrt-v4 mentions cite methods, not copied code). Anything ported later keeps its notice: pbrt-v3 BSD, pbrt-v4, Open PGL and Embree Apache-2.0, SmallVCM MIT, Kern23's code BSD-style (NVIDIA).
  - **Embedding.** Static or shared builds. Only the C ABI and core headers export symbols. A host can supply its own TBB (dispatcher) and Embree device, so a closed binary doesn't carry two versions of either. An embedding host's own `TBB::tbb` and `embree` targets, defined before the library is added, are the ones the runtime links (M2: mr-sanders' static Embree at instance level 4).
- **Documentation.** Doxygen API reference plus the tiered integration guide (§4.6).
  - A short written **conventions page**, versioned with the library, in the spirit of MaterialX keeping its specification apart from its code [MX, from memory]: what a deposit's flux means and how it is normalized, which side the cosine sits on (flux over kernel area is irradiance, so the host divides f·cos by the cosine), what `Picked::scale` and each kernel value are, and what the host must do for adjoint scattering. These are the places an integration goes wrong without a crash.
  - `cskref` doubles as test harness and integration example, as `testshade` and `testrender` do for OSL [OSL, from memory].
- **Conventions.** mr-sanders' `.clang-format` and `.clang-tidy`; concise comments; every method cites its source in code; every commit is reviewed by an independent agent.

## 9. Testing and validation

**Unit tests** (CPU, plus a device-compiled build of the HD parts):
- The kd walk matches brute force; `Knn` and query-kNN radii match brute force (from the MRS map test, repaired).
- E[pick] = gather (from the MRS map test, repaired). `Gather<K>` is unbiased and exact for n ≤ K.
- Kernels integrate to 1. W_l + W_p = 1.
- Guide:
  - chi-square tests of sampled ids against the table pdf, and of aim directions against the cone (Mitsuba-style χ² tests);
  - emitted power matches light power × target fraction within 3σ;
  - shuffled credit order gives a bitwise-identical table;
  - a credit clamps at 1e6 and a cell's sum stops at 2^64 − 1, where MRS's wraps (§6).
- The time kernel integrates to 1 on the shutter, edges included.
- Beam geometry matches the analytic result, and gather matches brute force (from the MRS beam test, which is disabled today and is rewritten).
- `sppm_update` matches pbrt-v3 bitwise on pbrt-v3's inputs; `radius::global` matches the KZ11 product.

**Consistency tests** on `cskref`, a CPU-only reference host with analytic scenes (GPU paths are validated through mr-sanders and pbrt-v4):
- **C1, mirror caustic** with exact irradiance. Global(α = 2/3) gives an RMSE slope of −1/3 ± 0.05 [KZ11 rates, KD13]; α = 1 plateaus at the kernel bias.
- **C2, IOR-1 caster:** the image must be unchanged (MRS ec10db5 practice).
- **C3:** with a glossy caster and an area light, the hybrid must equal PT.
- **C5, motion blur:** a moving caster with a tracking camera (Šik19 Fig. 7 setup) must equal PT. A build whose paths are all static must be bitwise identical to an untimed build.
- **C4 (M1b):** library SPPM in pbrt-v4 must match its own `SPPMIntegrator` (spectral, passLambda), within the replica confidence interval.

**mr-sanders regression** uses `scripts/verify.py` (§10).

**Performance.**
- google-benchmark: kd build, kNN, lookups by density, guide update, beams, GAS builds. Results are tracked on the fixed machines with ABBA, not on CI runners.
- End to end: `bench_ab.py` medians on the CPU, and paired-seed RMSE²·t against a 128–256 spp reference on the GPU (MRS method).
- `measure_peak.py` for memory, gated on the exact peak (wait4's `ru_maxrss`, `peak.py`, M2), which its 50 ms poll can miss.

**Robustness.**
- Allocation-failure injection at every site (Open PGL fork method).
- libFuzzer on build inputs: NaN, Inf, coincident, empty, huge counts.
- GPU out-of-memory through a refusing allocator.
- Failure-contract tests for each flavour.

## 10. Migrating mr-sanders

1. mr-sanders takes a pinned CausticsKit (FetchContent or a submodule) as its only path.
   - The §2 rows are replaced by `csk::` calls, and the moved code is deleted in two steps. M2 deletes the host-only code: `photon_map.*`, `photon_beams.*`, `photon_tree.h`'s walk, `photon_query` and `kPhotonLeaf`, the guide's table, feedback and learning, and the tracer's join and builds. M3 deletes the code a `.cu` file compiles, once the device calls `csk::optix`, `csk::beam` and `csk::gpu`: `SurfacePhoton`, `PhotonBeam`, MRS's `PhotonMapView`, the pick weight, `beam_estimate`, `BeamSum`, `quantize_visibility`, the guided emission, the MIS equations and `BoxAccel`. Until then the host rebuilds the device's structs from the library's arrays at upload.
   - Its record becomes payload beside the library's 24 B node, still 56 B a deposit (§0).
   - `seen_luminance` and the time handling become its weight functor; `beam_estimate`'s medium, phase and MIS terms become its beam functor.
   - Arithmetic order is preserved, and the math substrate copies match.
2. On the GPU, the `shade.cu`, `trace.cu` and `march.cu` programs call `csk::optix` and `csk::beam` bodies. `path_pool` uses `csk::gpu` for uploads, GASs, feedback and compaction. `BoxAccel` is deleted, and `Accel` stays for scene geometry.
3. Gates for every commit:
   - t0 22/22 bitwise.
   - Caustic scenes bitwise against the pre-migration build on cpu and on a single gpu: water-caustic, _misc_caustic, caustic-beam-test, volumetric-caustic, teapot-full, test_dispersion, test_transp_split, and classroom with surface caustics (classroom isn't under the repo's `scenes/`; its path is recorded in M0 or it is dropped from the gate). The pre-migration build runs with the same FTZ/DAZ mode as the library's tasks (§5).
   - xpu and multi-GPU: paired-seed RMSE ratio within noise.
   - GPU demo hashes unchanged.
   - t1 bands.
   - `bench_ab` ABBA within noise.
   - Peak RSS within +1%.
   - An independent agent review.
4. Changes to results (Q5, Q8 and M6 work) land only after M3, each under t1 and RMSE²·t gates.

## 11. Milestones

| # | Deliverable |
|---|---|
| M0 | Skeleton: CMake, CI, LICENSE-APACHE, LICENSE-MIT, NOTICE, CONTRIBUTING (DCO, contributions under both licenses), package config, a consumer test that links statically and dynamically and one that loads two namespaced copies. Snapshot of the MRS gate scripts and scene list |
| M1 | CPU core and runtime from moved code, with the generic records (tree fields reserved; the first microbench decides the hot/cold split, Q17), E interface, functors, the candidate test (§3.1; the disc query was dropped, Q20), `Deposited` radii, the adjoint helpers (§4.5), math substrate copies, error/memory/thread APIs and failure contract, plus repaired tests and a microbench baseline. Also the first non-MRS consumer: `cskref` at tiers 1–2 (§4.6: `Power`, `Global`, `Uniform`, `Gather`) passing C1, so the API is exercised by a second, minimal host before mr-sanders migrates onto it. Tag v0.1 |
| M1b | pbrt-v4 CPU SPPM on the library (Q18), in the private fork github.com/CausticsKit/pbrt-v4 (setup below the table). Its `SPPMIntegrator` keeps its camera pass and photon walk. Part 1 made its grid, gather and per-pixel update `csk::` calls (`PerQuery`, `Gather`, `sppm_update`, a spectral payload). Part 2 makes the lookup a parameter with three values (§3.2, §4.3, Q21): `grid`, pbrt's own code kept verbatim; `visiblepoints`, the classic style on the library (a `Deposited` map of the visible points, point-queried during the walk); and `photons`, photon storing with Kern23's cull mask. The library work they need comes first: the SPPM API fixes, `run_passes`, the cull mask, build statistics, the root box, walk cuts and the build grain (§5, §7). Gates: C4 against the unmodified integrator for each library style; `grid` bitwise with upstream at one thread; the two library styles within 1e-5 per pixel of each other, since they accept the same pairs. API fixes go back into the library before M2 starts. Deliverable: fork branch plus report (the styles, their timings against `grid`, the code each replaces). The library ends M1b at 0.2 (§7) |
| M2 | mr-sanders' host on the library: its CPU photon map, guide, beam BVH and CPU lookups, with its host-only code deleted (§10.1), bitwise on the CPU and one GPU and statistical on xpu. Deliverable: branch plus report (`migration/mr-sanders/M2-REPORT.md`). Done 2026-12-04 (§17): every §10 gate passed except the 168-file AOV gate (not run); multi-GPU bitwise on the 4070 and an RTX 3090 eGPU |
| M3 | `csk::gpu` and the OptiX bodies, with mr-sanders gpu, xpu and multi-GPU on them, deleting its device-shared code (§10.1). It runs its own multi-GPU gate and GPU and xpu ABBA. The device-only build for `Global` and `Deposited` (§6), tested against the CPU map on the same photons. The `CSK_HD` kd walk run on the device and tested against the GAS lookups (Q19). Deliverable: v0.3 plus report (the 4070 and a second local GPU). Done 2026-12-07 (§20), except GX2 and GX3 (the library's device-build and kd-walk timings) and the multi-GPU fault runs (§20), and the AOV gate (not run, as in M2). Tagged v0.3 that day, and mr-sanders re-pinned to it (GW9; §22) |
| M4 | Remaining standalone flavours: PerQuery (CPU), GatherKnn, `Gather<K>`. Volume points (`gather_ray`, CPU) with a test against brute force and a `cskref` fog scene that must match its beam render and path tracing. `cskref` at tiers 3–5 with examples (hybrid, SPPM) and C2, C3, C5. Deliverable: v0.4 plus validation report. Done 2026-12-05 (§18; report `docs/validation-0.4.md`) and tagged v0.4 on 2026-12-07, after v0.3 (Q29; §22) |
| M5 | Hardening: fault injection, fuzzing, sanitizers, determinism suite, budget and failure-contract tests. Done 2026-12-05 (§19) except CI's draft-PR run; all-platforms runs passed on m6-lib, which holds it (§20, §22) |
| M6 | Measured improvements, each gated, only winners landing: SIMD leaves on Embree's SIMD (§5, Q23), SoA leaves, the tree's candidates (§5: leaf size, per-node boxes with the query's clip, measured in M4 (Q25), sliding midpoint), a payload-register `Gather<K>` on the GPU (Q26), CK20 departures (Q5), MRS's side tests before the pick (§3.1), record compression (Q8), device kNN radii and GPU query-kNN, and the cull mask on the GPU for the RTPM flavour [Kern23 §3.7] (on the CPU since M1b). From M5 (§19): a fast-math raygen's kd walk at OptiX's level 0 against its default. Started 2026-12-05 (§21): the fast-math check passes, and the first item, pbrt-v4's classic-style gap, closed with nothing landed. Second session (§23): `gather`'s scan of 16 landed. On the GPU: the cull mask (§28), the Knn radii (§29) and the kd order built on the device (§30) |
| M7 | The rest of the pbrt-v4 fork (M1b did CPU SPPM): the CK20 hybrid on the CPU; on its wavefront GPU path, SPPM in both styles behind the same `"string lookup"` switch as on the CPU, each by one of §6's lookup routes chosen by M7's measurement (the user, 2026-12-05; §6), and the hybrid by both routes. API fixes go back into the library. Deliverable: fork plus report |
| M8 | v1.0: API and ABI freeze, integration guide (PG25 ch. 1-style checklist), release, public repository, and published benchmarks against pbrt-v4 across resolutions and scenes (the user, 2026-12-05; §21); the CPU AUTO budget off Linux (proposed, §19) |
| M9 | After 1.0: Metropolis helpers and visibility map (§3.3), spectral wavelength kernel (Q11), Šik25 emission tree and photon count, LWPM weights, CK20's atlas (Q4) and FG+'s guide (§3.4) |

**pbrt-v4 fork setup (M1b).** The repository exists, private and empty. At M1b: push upstream pbrt-v4 (github.com/mmp/pbrt-v4) unchanged to `master`, which stays a clean mirror of upstream; branch `causticskit` from it for all library work and make `causticskit` the default branch. Upstream updates go into `master` and are merged into `causticskit`. pbrt-v4 is Apache-2.0, so the fork keeps its LICENSE and notices.

## 12. Decisions

Q1–Q13 were decided on 2026-12-01: Q2–Q13 as recommended, and Q1 with the requirement that closed-source renderers can use the library. Q15 and Q16, raised by revision 3, were decided the same day as recommended. Q14, proposing the project to the ASWF, was dropped: the library is our own project.

| # | Question | Decision |
|---|---|---|
| Q1 | License | Dual Apache-2.0 OR MIT, with DCO; each user picks one. Both allow closed-source use. Apache-2.0 adds an explicit patent promise from contributors, which corporate users value, but it can't be combined with GPLv2-only code; MIT works everywhere. O3DE, Bevy and Rust use this pair [Licensing] |
| Q2 | Public header standard | C++17 headers and a C99 ABI, C++20 inside. VFX Reference Platform CY2024–25 is C++17 and CY2026 is C++20 |
| Q3 | Migration bar | Bitwise on CPU and single GPU, statistical on xpu and multi-GPU; result changes only after M3. M2 met it on the CPU, one GPU, xpu and multi-GPU, bitwise on the 4070 and a 3090 eGPU (§17) |
| Q4 | Guide memory (L·C·256 cells, unbounded under auto-tagging) | v1: over budget, the guide is refused and the host falls back to `Power`; mr-sanders stacks a fixed tile per pair, as `Pairs` does, so v1 has no atlas. After v1 (§22): CK20's atlas with a fixed total size [CK20 §4.2–4.3], if it is at parity |
| Q5 | CK20 departures (first-pass discard; eqs. 1–2 priors with clamped Ω; visibility over the unclipped footprint) | Test each in M6 under adaptive sampling; adopt only those that win |
| Q6 | Embree for CPU beams | Required when beams are on: already used by mr-sanders, and the least code |
| Q7 | GPU backends | OptiX only in v1. The DXR/Vulkan port path stays open (§3.4) |
| Q8 | Record compression (half-precision flux and direction [Kern23 Table 2]; Open PGL RGBE) | Only if M6 shows memory-bound scenes gain at equal RMSE |
| Q9 | Second host | pbrt-v4: CPU and GPU, spectral, with its own SPPM to validate against. The fork is a private repository in the CausticsKit organization (pbrt-v4 is Apache-2.0), and its CPU SPPM half comes first (Q18) |
| Q10 | When to go public | After M7 |
| Q11 | Spectral matching | v1: one wavelength set per pass shared by camera and photons [pbrt4], plus hero-channel RGB. Corona-style per-path matching in M9 if validated |
| Q12 | Naming | `csk::`, the `csk`/`CSK` C prefix, `include/causticskit/` (the user, 2026-12-07; `oc::`, `oc`/`OC` and `include/opencaustics/` until then) |
| Q13 | Metropolis timing | M9 after v1.0, with host-owned random numbers (§3.3). The alternative is before the freeze, costing one milestone and requiring replayable photon walks from every host that uses it |
| Q15 | Milestone order changed in revision 3: `cskref` tiers 1–2 move from M4 into M1 | Accepted. It adds the four simplest pieces to M1 and tests the API on a host that is not mr-sanders before two bit-exact migrations are built on it. The alternative keeps M1 smaller and finds API problems at M4 |
| Q16 | Point-based volume caustics as in Corona 2025 | Accepted: in v1 on the CPU (M4), GPU as an M6 experiment. It reuses the photon map and records, adds one query, and gives hosts a much simpler route to volume caustics than beams. I read Šik25 §4 for this but not Jar08 itself, so the estimator's details are to be checked against that paper at M4. Closed at M4: Jar08 read, and the estimator follows it (§18) |

Q17–Q19, raised by revision 4, were decided on 2026-12-01 as recommended.

| # | Question | Decision |
|---|---|---|
| Q17 | What of the record is public (Q3's 56 B record, §0 item 3) | Two steps. **Now:** the header keeps its 24 B and its layout, but only `pos`, `radius` and `host_bits` are public; the tree's fields are reserved. No cost, bitwise as before, and the structure can change after 1.0. **Measured in M1:** a hot/cold split, where the library owns a private node array (position, radius, tree fields) and the host's record is payload only, passed as `push(pos, payload)`. The host then embeds no library struct, the walk touches 24 B a node where it touches 56 B today, and Kern23 §3.5 stores photons this way (boxes, flux and direction in separate buffers). Layout doesn't change results, so the bitwise gate holds either way; the risk is one more memory fetch per accepted photon on the GPU. The split is adopted if the M1 microbench shows the CPU walk no slower, and it is reverted if M3's ABBA shows a GPU loss outside noise. **Decided in M3:** GW3's split cost the shade launch 3.9% on water-caustic (GX1), so a GPU map under an IAS or GAS interleaves each record and its node again, record first (`optix::Photon<R>`), and the CPU and a GPU map under no accel keep the split. Its gain rests on the backend issuing the record's and the node's loads together: the intersection program loads the record before the radius test and weighs it only inside the radius, and only the compiler keeps that order (SASS checked on driver 615.78) |
| Q18 | When pbrt-v4 first uses the library (Q9, Q15) | pbrt-v4 CPU SPPM and C4 move from M7 to a new M1b, before the mr-sanders migration, in a private fork under the CausticsKit organization. It is the argument that moved `cskref` into M1, with a stronger oracle: pbrt's own `SPPMIntegrator` on its own scenes, spectral, with `passLambda` and its per-pass time. It tests `PerQuery`, `Gather`, `sppm_update` and host-defined spectral payloads on a codebase that isn't ours before two bit-exact migrations fix the shapes. The hybrid and the GPU half stay in M7 |
| Q19 | A lookup on the GPU without a ray-tracing pipeline (§5, §6) | The kd walk is `CSK_HD` and is tested on the device in M3; OptiX stays the documented fast path. The walk costs a 66-entry stack in local memory, and MRS measured the GAS 1.00–1.17× better in RMSE²·t over its five caustic scenes (21a7dd4), so MRS doesn't use it on the device. It gives wavefront hosts lookups with no pipeline change, and the same to any backend the core headers compile for (HIP, SYCL, Metal with a C++ kernel language), long before a DXR or Vulkan port |

Q17's measurement (M1, bench/BASELINE.md): the split layout's lookups were faster than the interleaved layout's in every case measured on the CPU, so M1 adopted it. On the GPU, M3's ABBA (GX1) found GW3's split 3.9% slower in water-caustic's shade launch; removing the record fetch's wait for the radius test over the split arrays recovered none of it (Q17's R, oc-work `out/q17/time`), and interleaved elements recovered all of it (IH, `out/q17/ih-time`). The landed form against M2 (`out/q17/final`, rule sha256 4fb222c2; Q/M2 with its 95% interval): water-caustic's shade launch 1.0003 [0.9986, 1.0021] and whole render 0.9836 [0.9794, 0.9878] over 6 units, within the rule's bar of 1.003, and its upload 0.6965 [0.6850, 0.7083]. class's and misc's shade launches are unresolved, 0.9948 [0.9817, 1.0080] and 0.9963 [0.9822, 1.0106] over 8 and 12 units, while their whole renders are 3.0% and 2.2% faster; the user accepted them, and the tradeoffs in `out/q17/q17a/r2/n10.md`, on 2026-12-07 (§20).

Q20 was decided during M1, to confirm with the user.

| # | Question | Decision |
|---|---|---|
| Q20 | Jensen's disc query (§3.1, M1) | Dropped from v1. Jen01c §2.3.1 describes the disc only as the sphere compressed along the surface normal, gives no thickness and defers to Jensen's 1996 dissertation, which was not obtained, so a thickness would be invented. Hosts reject photons across corners and thin geometry in the `accept` candidate test instead, e.g. by face normal [Kern23 §3.6]. The alternative: obtain the dissertation and source a thickness |

Q21–Q23 come from M1b and were decided by the user: Q22 and SPPM on the GPU on 2026-12-05 (§6, §21).

| # | Question | Decision |
|---|---|---|
| Q21 | SPPM's styles in the pbrt-v4 fork (M1b) | Both on the CPU, beside pbrt's grid kept verbatim: classic (`visiblepoints`) and photon storing (`photons`), on one kd-tree, with no hash grid in the library (§5). The docs give the user's advice for the hybrid case, a path tracer's caustics solver that deposits photons on surfaces only after specular events: store photons rather than camera positions, since photons land on only a few surfaces. On the GPU (M7): both styles, each by one lookup route chosen by M7's measurement (decided 2026-12-05, §6) |
| Q22 | The fork's default lookup | `grid`, always, and the fork keeps its `"string lookup"` switch (the user, 2026-12-05; §21). M1b's rule, declared before its final timing, kept `grid` unless `visiblepoints` was faster than or equal to it in every configuration of the resolution and photon-density sweeps; it was not in 4 of 13 (the fork's CAUSTICSKIT.md §13) |
| Q23 | The SIMD library for leaf kernels (M6) | Embree's, vendored as Open PGL vendors it, not MRS `simd.h` (§5); mr-sanders moves onto it too. Decided on 2026-12-02 |

Q24–Q32 come from M4 (plan-m4 §13, its numbers in brackets). The user was away, so the answers below were taken as plan-m4 recommended; they are the user's to confirm.

| # | Question | Answer taken |
|---|---|---|
| Q24 [Q1] | A C entry for `gather_ray` (`cskPhotonMapGatherRay`) | None until a binding asks; a C host reaches `gather_ray` through the C++ core, as it reaches `pick` (D6, §18) |
| Q25 [Q2] | Per-node boxes for `gather_ray` [Jar08 Alg. 1] | Not in M4. On the fog's own rays they test 4.8–5.5 times the nodes and run 2.3–2.7 times slower, since no query radius narrows them; only at the photons' own radii are they faster (0.78). M6 at the earliest, with the query's clip applied to the boxes (`docs/validation-0.4.md` §6). Not measured in M6's first session, and the shaft's ABBA is dropped (§21) |
| Q26 [Q4] | `Gather<K>` on the GPU, and its name | The visitor `csk::KList<K>` (Kern23's "list") through M3's pointer-carrier `csk::optix::gather`, so no new OptiX body; tested on an RTX 3090. A payload-register body of K + 5 words is an M6 candidate |
| Q27 [Q5] | `cskref`'s glossy caster | Modified Phong, about 20 lines from Lawrence's notes, which cite Lafortune and Willems 1994 (not read), not pbrt-v4's Trowbridge-Reitz conductor |
| Q28 [Q6] | Volume points in the hybrid's MIS (`mis::scatter`) | No: no source weighs points against medium scatters (mr-sanders weighs beams). M7, or with a source |
| Q29 [Q7] | Release order | v0.4 waits for v0.3: the version stays 0.2.0 until M3's release, then becomes 0.4.0 (`v0_4`) and is tagged |
| Q30 [Q9] | The consistency checks' statistics | Welch's t with Welch-Satterthwaite degrees of freedom, Bonferroni at family α = 0.01, calibrated by A/A runs at 1x, 4x and 16x. An A/A passes on Kolmogorov p > 0.01 and red pairs within Binomial(pairs, 0.01) at 0.01, not plan-m4 §7's "no family red", which a calibrated test fails 18% of the time at 20 pairs; at 16x, the fog's beams, C5's hybrid and C2's caustic path tracing had 1, 1 and 2 red pairs. Every A/A passed by this rule, so MRS 38805f4's block fraction plus KS, plan-m4's fallback, was not needed |
| Q31 [Q10] | Where the validation report lives | `docs/validation-0.4.md` |
| Q32 [Q11] | `RayQuery`'s [t0, t1) against `beam::Query`'s closed window | Both kept, documented in `docs/conventions.md`: the beams' window is mr-sanders', which M2 gates bitwise |

## 13. Revision 3 changes

Found by auditing the plan against mr-sanders 230e2ac and the cited texts.

**Corrected facts**
- The record header is not a prefix of `SurfacePhoton`; the layout is reordered and pair + cell merge into one id (§0, §2).
- The MRS scripts and tests are untracked, and both photon tests are stale (§1, §2, §9, M0, M1).
- `StreamPick` lives in `lights/reservoir.h` with OpenQMC includes; more of `math/` is needed than listed (§2).
- MRS has three beam programs, not two (§2, §6).
- The library's share of a GPU deposit slot is 113 B, not 225 B (§7).
- MRS feedback adds are not saturating (§5, §6, §7); the library's saturate from M5 (§6).
- Timed surface builds overwrite the spatial radius, and beams set time widths differently (§3.3).
- More unsourced constants are listed, and S_lo is noted as kept (§2).
- The moved code is C++20 where the public headers are C++17 (§2).
- The classroom scene isn't in the repository (§10).

**Corrected citations**
- SmallVCM's radius differs from the KZ11 recurrence by a constant, not only before the limit (§5).
- The argument against `PerQuery` on the GPU is partly ours, not Kern23's (§6).
- Šik25 §2.4 supports wavelength matching in principle; the exact RGB hero channel is MRS's (§3.3).
- Šik25 §3.4 covers reflective/refractive passes only (§4.4).
- Veach's adjoint BSDF is §3.7.6 (§1).
- Jensen's and Silverman's section numbers disagree with the ones in the MRS code and are marked unconfirmed (§1).

**Design changes**
- The `Pairs` guide takes one prior weight per pair from the host, with CK20's prior as a helper, so the MRS prior (7-point mean pdf, floors) no longer shapes the public API; tile resolution is a parameter (§4.1, §4.2).
- Namespaced symbols so two versions can share a process (§4.2).
- Portable per-ISA dispatch replaces the ELF-only mechanism, and NEON is no longer excluded (§5).
- Runtime tasks set FTZ/DAZ themselves (§5, §10).
- Integration tiers define and test "simple to use" (§4.6); the C++ wrapper's pass is typed (§4.2).
- `cskref` tiers 1–2 move into M1 (§11, Q15).
- Volume points with the beam radiance estimate move from out of scope into v1 on the CPU (§3.1, §4.2, §5, M4, Q16).

**Taken from OpenImageIO, OSL and MaterialX**
- Per-minor inline namespace, written version rules, version and deprecation macros (§7).
- A feature query, named statistics, sized desc structs and error severities (§4.2, §7).
- A conventions page, and `cskref` as harness and example (§8).
- Confirmed, no change: OSL keeps its host interface twice, as a virtual class for the CPU and `rs_*` free functions for the GPU, with a comment asking that they be kept in sync. The plan's single set of functors compiled for both avoids that. OIIO's SIMD is chosen at compile time through wrapper types that cover SSE, AVX and NEON, which is how core-header lookups inlined into the host behave (§5).

## 14. Revision 4 changes

A review of the architecture against the goal (simple and flexible for any engine), and of the literature. Read for it: CK20 in full; Šik25 (PG25 ch. 3) in full; Kern23 §3.1–3.2, §3.6, §3.8; Jar08 §4; Jen01c ch. 2; pbrt-v4's `SPPMIntegrator` and its OptiX programs; MRS `photon_tree.h` and `photon_kernel.h`.

**Checked and found correct**
- CK20: eqs. 1–2 and 5–9, the 1/n blend, spp = 2n − 1, the discarded first pass, the pick ∝ energy / r², the clipped lookup radius, the two visibility buffers.
- Šik25: every section the plan cites (§2.2, §2.4, §3.1–3.4, eq. 26, §4.1–4.2).
- Kern23: the K-list weighted n / min(n, K), and the note that per-pixel radii would need the global maximum.
- pbrt-v4: one wavelength set and one time per SPPM pass, shared by camera and photons.
- KZ11: the recurrence's constant against SmallVCM's closed form (1/√Γ(5/3) = 1.05), and the −1/3 RMSE slope C1 tests.

**Corrected facts and citations**
- The two "Jensen 2001" numberings are two documents. The MRS code cites the SIGGRAPH 2001 course notes [Jen01c], whose sections match (§1).
- Reach pruning is not unsourced: Jar08 Algorithm 1 (§4). `Knn` radii have a graphics source as well, Jar08 §4 after BMP77 (§3.1, §5).
- The volume-point structure no longer waits for M4: Jar08 uses the photon kd-tree itself (§5).
- "No invalid combinations" contradicted §3.3 and §6; the three refused combinations are now named (§0).
- The determinism guarantee covers what the runtime compiles, not lookups inlined under the host's flags (§7).
- Sources added: HOJ08, JC98, BMP77, PP98, SW00, Fan05, GKDS12, HPJ12, UPBP, Igehy99, Sch07 (§1).

**Design changes**
- `Deposited` radius policy: CK20's own, absent from revision 3 although `Aim` already returns the footprint (§3.1, §3.2, §5).
- A candidate test and a disc query on every estimator, because rejection after selection biases `GatherKnn` and `Gather<K>` (§3.1, §4.2).
- A device-only build for `Global` and `Deposited`, so the GPU API doesn't assume a CPU round trip (§4.2, §6, M3).
- Wavefront hosts are a named integration case with two routes (§6).
- Adjoint helpers and two host self-check scenes (§4.5).
- The C ABI's scope is stated: runtime only, plus one callback gather for bindings and tests (§4.2).
- Real-time screen-space caustics and global maps with final gathering are named as out of scope (§3.4).

**Decided by the user the same day, as recommended** (§12): only `pos`, `radius` and `host_bits` of the record are public, with a hot/cold split measured in M1 (Q17); pbrt-v4 CPU SPPM runs on the library before the mr-sanders migration, as M1b (Q18); and the kd walk compiles for devices (Q19).

**Not changed, but worth knowing**
- The code this plan generalizes is 2,384 lines (`render/caustics/` at 230e2ac). Seven flavours, two volume methods, two devices, a C ABI and two hosts are a large surface to freeze from that base, and only one flavour has production-style testing behind it. The tiers (§4.6) are the right guard; M4's flavours should be cut, not rushed, if M2–M3 run long.
- Silverman's section numbers (§2.6, §2.10, §5.3) match my memory of the book's contents, and the MRS code's "sec. 5.4" for the Np-nearest radius does not (5.2 is the nearest-neighbour method). I did not have the book; cite Jar08 §4 in code instead.

## 15. Revision 5 changes

What M1 shipped, recorded:
- Q17's split is adopted on the CPU: the library keeps a 24 B node per deposit and the host's record is payload beside it (§0, §2, §10, §12; bench/BASELINE.md).
- The §4.2 sketch, the §4.3 loops and the C ABI rules follow the shipped API.
- Jensen's disc query is dropped (§3.1, Q20).
- Citations from re-reading Jen01c and Kern23: the cone filter is Jen01c §2.3.2, roulette Jen01c §2.1.2, and the corners and thin geometry the candidate test handles come from Kern23 §3.6 (§3.1, §4.1).

## 16. Revision 6 changes

What M1b shipped, recorded:
- The pbrt-v4 fork has both SPPM styles on the library beside pbrt's grid; §3.2 has the classic row, §4.3 sketches both, and M1b's row in §11 its scope and gates (Q21, Q22).
- The SPPM API's fixes from the fork's report: `PixelState<S, F>` and `sppm_update` on the host's own fields, `PhotonMapView::host_bits(i)`, records for hosts with one wavelength set per pass (§4.2, §4.3, §4.5), and the halving fallback as `run_passes` (§7).
- The kd-tree's root box, walk cuts and build grain, the cull mask, and the measured case against hash grids (§5). SIMD leaves take Embree's SIMD library, and pbrt did not trigger them (§5, Q23).
- Version 0.2 and the later milestones' labels (§7, §11); GPU work is tested on the local 4070 and a second local GPU (§8, M3).

## 17. Revision 7 changes

What M2 shipped, recorded (report: `migration/mr-sanders/M2-REPORT.md`):
- mr-sanders' CPU photon map, guide, beam BVH and CPU lookups are on the library, pinned at m2-lib c1f851b. Its six commits sit on its main 5dd3702, which renders 230e2ac's CPU images. CPU and single-GPU renders are bitwise at every commit (the GPU from the second, the first changing no source), and xpu matches statistically. Its host-only code is deleted, and its device-shared code goes in M3 (§10.1, §11).
- What the library gained for it: an embedding host's own TBB and Embree targets (§8), `BeamMap::size()` and `generation()`, 16 host bits in the beam header (§7), `add_feedback` over a CUDA atomics table, a beam build that sets `csk_reserved`, and pass deposits in 32 MiB chunks, which took M2's peak RSS from above main's to 10-18% below it at a measured system-time cost (§7). The exact peak gates memory (§9).
- Gates: the 168-file AOV gate was not run (its scene is not on the machine). The ABBA put M2 within the pre-registered tolerance of main on every scene on the CPU, and, after a reboot on 12-04 evening, on the GPU and xpu (_misc_caustic on the GPU 3% slower, inside its tolerance). Multi-GPU, run the same evening on the 4070 and a 3090 eGPU, is bitwise at the final code: one GPU's image and main's. The photon-side loss seen on 230e2ac with the earlier pin is gone at the final one (§11, Q3).
- For the user to confirm:
  - the M2/M3 split;
  - host bits in the beam header rather than a host record;
  - mr-sanders' own RTCDevice for its beam map;
  - the automatic budget clamping a pass (§7), where mr-sanders had none;
  - the CMake floor of 3.25 in mr-sanders;
  - the chunks' system time.

## 18. Revision 8 changes

What M4 shipped, recorded. The validation report is `docs/validation-0.4.md`; the plan was plan-m4 revision 2, kept outside the repository. Nothing was cut.

**Shipped**
- **Core** (+206/−16 lines). `csk::gather_ray` with `RayQuery`, the beam radiance estimate of volume points over the photon kd tree [Jar08 eqs. 18–22]; `Kernel::Biweight`; `HgMedium`'s volume-point overload; `csk::KList<K>` and `detail::pcg` [Kern23 §3.8, JO20]; `radius::global`'s `dims = 1`, the beams' radius sequence [PPB11 eqs. 16–17]. No C ABI change but a comment, `CSK_VIEW_VERSION` stays as it was (2 then; Q17 later took it to 3, §7), and the OptiX programs' PTX is unchanged.
- **Tests.** `gather_ray` against brute force, unbiased, and counting a photon once over tiling segments; `KList` exact up to K, unbiased and uniform, on the CPU and through `csk::optix::gather` on an RTX 3090; a timed build whose every h is 1 bitwise as an untimed one, photons and beams (C5's second sentence, §9).
- **`cskref`**, a file per mode family: `tier1 knn` (`gather_knn`), `c1 klist`, `tier3` and `c1 pairs`, `sppm` in both styles, S1 with a path tracer (`s1`), tier 4's hybrid with C3 and C2, C5 (`motion`, `--static`), and the fog (volume points, beams and path tracing; `--collision`, `--progressive`).
- **Statistics** (Q30). Every check passes at 16 times CI's samples with SE ≤ 0.22% of the total, and every A/A run passes by Q30's rule. Halving the kernel radius moves no hybrid bin by more than 0.21 of the gate's SE.
- **Bench.** `bench/gather_ray.cpp`: the library's walk against Jar08's per-node boxes (Q25).
- **Docs.** `docs/conventions.md`'s volume points and `KList`; integration pages for tiers 3–5 and SPPM (`docs/tier3-guided.md`, `tier4-hybrid.md`, `sppm.md`, `tier5-extras.md`); the validation report.
- **CI.** The consistency checks (label `consistency`) run in the linux-gcc job only, for plan-m4 §9's CI budget.

**Decisions D1–D11** (plan-m4 §3; the user's to confirm, with Q24–Q32)
- D1. `gather_ray` walks the existing kd tree: each range's implicit box, grown by its scalar reach and clipped to the query's radius. This is Jar08 §4's ray-BBH traversal, with this plan's scalar reach (§5) in place of Alg. 1's boxes, so no node field is added.
- D2. `Kernel::Biweight` is in the core enum only, with no `CSK_KERNEL_BIWEIGHT` until a binding asks.
- D3. A segment is the cylinder t0 ≤ tᵢ < t1 [Jar08 eq. 18], not a capsule, so segments that tile a ray count each photon once.
- D4. The query radius is r(t) = r0 + dr·t with dr ≥ 0 [Šik25 §4.1's conical beams], clipping each photon's radius as `Query::r` does; dr > 0 needs r0 > 0.
- D5. A volume-point record holds Φ/c, Jar08 eq. 21's αᵢ/N, with c the density at which the walk deposits: σ_s at scatter events (Šik25's recipe), σ_t at every collision, channel 0's for a chromatic walk. The functor multiplies by σ_s·Tr·p.
- D6. No C entry for `gather_ray` (Q24).
- D7. `Gather<K>` is a visitor, `csk::KList<K>`, in its own header (Q26).
- D8. Per-node boxes are measured in M4 and adopted no earlier than M6 (Q25).
- D9. `cskref` is split into files and gains one scene family, S1, with options: a quad light, a modified-Phong caster (Q27), an IOR-1 sphere, a homogeneous medium box and rigid motion.
- D10. The statistical gates of Q30, with exact regions, a paired test where estimators share photons, and a power requirement (SE ≤ 0.25% at the milestone size).
- D11. M4's lanes are CPU-only, and its one GPU item waited for the GPU.

**Q16 closed.** Jar08 was read for M4, and the estimator follows it:
- "the kernel in the beam estimate is normalized for 2D" (§3.4): `gather_ray`'s kernels are 2D, and its progressive radius is `Global`'s `dims = 2` [PPB11 §4];
- eq. 21, (1/N) Σ Kᵢ Tr(x↔x′ᵢ) σs(x′ᵢ) p αᵢ with x′ᵢ = x + tᵢω and tᵢ = (xᵢ − x)·ω: `visit(i, tᵢ, w)` and the functor's terms at tᵢ;
- eq. 22, "Silverman's two-dimensional biweight kernel": `Kernel::Biweight`;
- §4, each photon's radius the distance to its nth nearest photon, and the kd tree reused as a bounding-box hierarchy over the photon discs, traversed by "a standard ray-BBH intersection traversal": `Knn` and D1;
- §3.3, ∆Φᵢ = αᵢ/N, with σs at the upstream vertex (eq. 9), and Šik25 p. 78, "volume photons are the vertices of the photon path that correspond to scattering events": D5.

**Deviations**
- **Tier 5's GPU example.** `cskref` is CPU-only (§9), so tier 5's page (§4.6) takes M3's `tests/gpu` programs as the GPU part's example, not a `cskref` one.
- **Per item** (`docs/validation-0.4.md` §8): the A/A pass rule, red pairs within Binomial(pairs, 0.01) rather than none (Q30); `gather_ray`'s box step |x|·2⁻²³ in place of `nextafter`, with a 2⁻²¹ rounding margin no test isolates; `KList`'s slot by Lemire's multiply-shift; C3's caustic narrower than 16 px; C5 gated on strips along v and the total, its time blur being several pixels; `c1 klist` gated on two slopes, the gather's and the list's excess; no `ck20_prior` on S0, which has one pair; `c1 pairs` at 36.6 s, over plan-m4's 30 s a check; the SPPM bias bound at r0²; the bench at about 300 lines against 150.
- **The kernel's bias in bins.** Plan-m4 estimated it at ≤ 10⁻³ relative. Halving the radius at 16x moves C3's bright bins by at most 0.054%, but a bin holding 0.13% of the total by −0.49% ± 0.30%, about 0.16 of the gate's SE there.

**Moved to M6** (M6 row, §11)
- the shaft's ABBA for per-node boxes, which did not fit a 15-minute timing session, with arm B;
- an arm B that applies the query's clip to its boxes, which has no source and was not measured;
- the payload-register `Gather<K>` (Q26).

**`cskref`'s size against plan-m4's risk 7.** `cskref` is 2,854 lines (2,546 of host code, 242 of unit tests, 66 of CMake), against plan-m4's estimate of about 1,350 and risk 7's about 1,600. Most of it is the scene, path tracer and medium walk a renderer already has. What §4.6 measures is the library-facing code per tier: 26 lines for tier 1, 16 for tier 3, 15 for tier 4 on top of the photon side's 12 (27 for the hybrid, against risk 7's alarm at about 40), 25 for tier 5's volumes, and none for motion blur beyond three arguments.

**For the user**
- Q24–Q32 (§12) and D1–D11, taken while the user was away.
- A candidate API finding under §4.6's "functor": `csk::optix::gather_anyhit<V>()` needs a named visitor type, and the library ships none for a deterministic full sum (only `KList<K>`), so a GPU host writes one, as the tests' 6-line `LinkVisit`. A library `FixedSum` or flux visitor would close it; v0.4 was tagged without one (§19, §22).
- SPPM's classic style deposits pixel indices, `csk::PhotonPass<uint32_t>`, by design (Q21's classic style); not counted as an API finding.
- `csk::FixedSum` truncates every term, about −0.5 in the last place per add; the fog's beams ran −0.15% low at 64 times CI's photons (`cskref fog 64`, p 3.9e-7) until `cskref` scaled its terms. Changing it is a library and mr-sanders bitwise decision (M5).
- The v0.4 tag follows v0.3's (Q29), after one all-platforms run on m6-lib's tip, which holds M3–M6 (the user, 2026-12-06). Done 2026-12-07 (§22).

## 19. Revision 9 changes

What M5 shipped, recorded. The plan was plan-m5 revision 2, kept outside the repository. M5 changes no API, ABI or version.

**Shipped** (each item's commits, by subject)
- **Reservation refusal**: "Tests: reservation refusal sweeps at every charged site, transient and persistent". SQLite's out-of-memory loop in both its modes, the k-th reservation refused and then the k-th and every later one, each refusal checked as Embree's tests check theirs: the documented error and failed state, and the bytes back to 0.
- **Allocator failure**: "Tests: allocator failure at each new of a call, in turn, at every uncharged CPU site", the same loop over `operator new` on a calling-thread dispatcher.
- **GPU contracts**: "Tests: GPU contract tests: a host's pending error, a sticky fault, threads, persistent refusals" and "Tests: AUTO refuses a GPU device where no more than 256 MiB is free".
- **CPU contracts**: "Tests: ocNewBeamMap without beams, and ocGuideAddFeedback from eight threads" and "Runtime: a run whose use throws leaves the map empty" (the fix below).
- **Determinism**: "Tests: builds are the same bits whatever order a dispatcher runs tasks in", "Tests: one GPU gives the same bits run to run" (§7's single-GPU property, now tested on an RTX 3090) and "Tests: ocPhotonMapGather runs in the caller's floating-point mode". `docs/conventions.md` names the tests of its claims.
- **Fuzzing**: "Fuzz: libFuzzer targets over photon maps, guides and beam maps" and "Fuzz: a corpus fold starts afresh, and a seed for the guide's weight check". Each target ran 600 s on four workers; ctest replays the corpus (32 KiB) and `fuzz/regress/`, which a fold leaves alone.
- **Sanitizer lanes**, local, once per milestone on the RTX 3090 (CI has no GPU): compute-sanitizer's memcheck with its leak check, and initcheck, over the 35 GPU tests that make no OptiX call, found 0 errors and 0 bytes leaked; the sticky-fault and memory-hog tests pass in the plain and the ASan builds. `docs/testing.md` gives the commands.
- **Failure contract per flavour**: "ocref: each flavour's response to a failed pass, PLAN.md 7's failure contract". Six `consistency` tests pass with every third pass refused, a pass capacity, or the Pairs guide refused. Two mutant hosts fail: one counts C1's failed passes, one keeps C3's MIS weights without photons (p 4.26e-4).
- **ABI**: "Tests: the C consumer builds, gathers and guides, and calls GL9's device builds". The shared CUDA runtime is tested as a property: the runtime and a static host load `libcudart.so.<major>`, and every `cuda*` symbol binds there. The `CMAKE_CUDA_RUNTIME_LIBRARY` setting alone is not tested, since `CUDA::cudart` decides the link. plan-m5's `nm -D --defined-only` check was not added: a static-cudart mutant passes it.
- **Docs**: "Docs: each determinism claim with its test, and how to run the test lanes" (`docs/testing.md`).

**The library fixes** (plan-m5's D2: a test that finds a breach lands with its fix)
- Five Core commits, each in its entry below: Q2's saturating adds (Saturating feedback adds), and GH6-F1, GH6-F2, GH6-F3 and `FixedSum`'s rounding (For the user).
- `cskPhotonMapRunPasses` kept the map of the range whose `use` threw, where `causticskit.h` says the run ends as a failure with the map empty. `src/photon_map.cpp`'s run now clears the map before it rethrows. Only a throwing `use` takes that path, so mr-sanders' bits are unchanged.

**Saturating feedback adds** (plan-m5 GH10; Q2, researched at the user's request)
- "Bench: saturating feedback adds against the library's, on every CPU and a GPU" timed a compare-and-swap loop that stops at 2^64 − 1 against the plain add, on one credit a thread over 2^20 cells: 1.66x on the CPU (20 threads) and 37x on the RTX 3090.
- "Core: feedback adds saturate at 2^64 - 1, by fetch-add and a fix-up": the library's add, so `csk::guide::credit`, `cskGuideAddFeedback` and `cskGpuGuideCollect`, saturates as Linux `refcount_t` does (§6), and every cell ends at min(sum, 2^64 − 1) in any order. On the same pattern it costs 0.98x on the CPU and 1.00x on the GPU, within noise, which is §6's adoption test; a credit-only kernel whose warps each credit one cell costs 1.13x. Its cost in a whole renderer is unmeasured. mr-sanders' cells wrapped instead, so its bits change only where a cell would have wrapped; the user put correctness first (12:05).
- Reach: a cell reaches 2^64 − 1 (where it used to wrap) after 2^40 credit units between updates, about 1.1e6 credits at the 1e6 clamp. mr-sanders, with radiance of order 1, one update a pass and about 10^7 samples a pass, does not get there; a valid host can, as in photometric units [LdR14 §5.1.1], where the sun gives 1.05–1.14e5 lux [LdR14 §4.6 n. 29], so a sunlit white Lambertian floor is E/π ≈ 3.5e4 cd/m², and a caustic 30 times brighter credits the clamp at every lookup.

**Every site** (plan-m5's D1)
- §9's "every site" is every allocation the library makes, through its three hooks: reservations through `CSKMemoryFunction` (Embree's BVH included, through its memory monitor), the C++ `operator new` (process-wide, so Embree's calls on the calling thread too), and `CSKGpuAllocFunction`. `malloc`, `posix_memalign` and `mmap` inside TBB, Embree and the CUDA runtime are not hooked: an interposer is a full malloc replacement under glibc's rules, and cannot reach Embree's `mmap`.
- Every failure Embree 4.4.1 reports is `RTC_ERROR_OUT_OF_MEMORY`, which the library maps to `CSK_ERROR_OUT_OF_MEMORY`. It is not exception-safe for `operator new` failure (GH2-1 below).

**Recorded, not tested** (plan-m5's D7)
- A build of more than 2^32 − 1 deposits fails with `CSK_ERROR_CAPACITY`: reaching it takes about 103 GB of headers. The check is in `src/pass.cpp`.
- The upload's final stream sync: no reliable test of DMA timing exists.
- Compact's scratch re-allocation, unreachable while count ≤ slots.
- TSan with beams: libembree and libtbb are not instrumented.
- §7's "any ISA variant": the runtime has no ISA dispatch before M6.
- The kd tree's depth bound of 32 (§7): median splits give depth ⌈log2 n⌉ < 32 for n < 2^32.

**Deferred items' dispositions**
- `gather_ray`, which has no C entry (§18, D6), is fuzzed through C++ in `fuzz_photon_map`, for robustness only. Its correctness stays with the brute-force and unbiasedness tests.
- Recorded, each with its reason: `gather_ray`'s 2⁻²¹ rounding margin (§18; isolating it needs boundary constructions no contract asks for), owner M6 if its SIMD leaves touch the step; GPU build inputs, not fuzzed (libFuzzer cannot see device code, CI has no GPU), whose validation is unit-tested; the sanitizers' skip of `PassMemory.DepositsStayOutOfTheArenas`, since their malloc is not glibc's; the fog and the `consistency` label outside CI's sanitizer jobs, too slow there; the CUDA 12.0-12.4 entry-point path, which only CI's `cuda` job compiles.
- Whether a fast-math raygen's kd walk finds the same photons at OptiX's level 0 as at its default is untested (`docs/conventions.md`, Determinism). Owner M6, whose payload-register `Gather<K>` touches the raygen.
- The CPU AUTO budget off Linux (§7: 1 GiB where `/proc/meminfo` is not read), which no milestone owned: owner M8, proposed.
- mr-sanders' side, not M5's: re-running M2's 1 GiB budget check (W3) at its final pin (with the decision on mr-sanders' CPU budget below), one GPU faulted beside a healthy one (M3's GW7), and device parity on real maps.
- A collect's credits lost on `CSK_ERROR_DEVICE`, which `causticskit_gpu.h` allows, are what the GPU contract tests expect.

**Cut** (plan-m5 §8)
- **The saturating-add measurement**, cut, then run (GH10); the library's adds now saturate (Saturating feedback adds, above).
- **compute-sanitizer over the OptiX tests**, cut, then run once later in the session on the RTX 3090, for information (OptiX 9.1 is not in its support table): 34 of the 36 GPU tests that make OptiX calls ran (two skip with one GPU). memcheck with its leak check: no memory error and 0 bytes leaked; its 12 reports are three map tests' deliberate host error. initcheck with `--check-optix`: its report on the compacted size OptiX writes and `Accel::build` reads back (2), and the tool's own failure in `GpuThreads.SeparateObjectsWorkAlike`, a hardware exception (Xid 13 and 43) even with no kernel checked; the test passes plain, under memcheck and under initcheck without the flag, so it is classified as the tool's, not a library defect (the trigger within the test was not isolated).
- **Two GPUs**, the RTX 3090 and the 4070, cut, then run later in the session: the five two-GPU tests pass with either as device 0 (`OptixLink.TwoGpusTraceOneMap` at OptiX's default level, at level 0 and with validation), and `OptixTest.OneGpuRepeatsItsBits` passes on the 4070 at the same three; no Xid. The rest of the GPU suite was not in plan-m5's lane and did not run on the 4070: before v0.5, proposed.

**CI**
- `linux-asan` builds the fuzzers, replays their inputs (label `fuzz`, blocking) and fuzzes each target for 20 s without blocking, uploading any crash's input. `linux-gcc` runs the six failure-contract tests. The `consumer` test, in every job but `linux-asan` and `linux-tsan`, runs the C consumer, and in `cuda` also the CUDA runtime checks.
- One run of M5's branch at the fuzzers' commit took 28.2 job-minutes on Linux and CUDA, against 21.2 for M5's base: 7.0 more, where plan-m5 estimated 4. `linux-gcc` +197 s (the six tests 103 s), `linux-asan` +148 s (the fuzz step 64 s), `linux-tsan` +63 s, `cuda` +32 s, `linux-clang` −23 s. At 40 runs a month, about 280 of GitHub Free's 2,000 minutes.

**For the user**
- plan-m5's Q1–Q9, taken as recommended while the user was away: the three hooks above (Q1); the saturating-add measurement cut (Q2), which GH10 then ran, and the library's adds now saturate (above); in CI, a blocking corpus replay and a non-blocking 20 s fuzz step (Q3); the corpus in the repository, at most 64 KiB (Q4); TSan without beams (Q5); no version bump or tag (Q6); GW7 left to mr-sanders (Q7); no pending decision taken (Q8); the RTX 3090 attached, so the GPU items ran on it (Q9).
- **The user's decisions (2026-12-05, 12:05).** A correctness fix may change mr-sanders' bits ("if you're fixing correctness, then identical output is not a worry"): a parity test that pinned the old behaviour is updated, and the change recorded. mr-sanders' bits change only where they were wrong: rarely, at a cell past 2^64 − 1 (Q2), a weight that is not finite (GH6-F1) and u = 0 where the first bucket has no mass (GH6-F3); and in nearly every beam sum, where a term below 2^-9 whose fraction of 2^-32 rounds up gains one unit (`FixedSum`, below), so mr-sanders' beam scenes are no longer bitwise at its first pin that holds M5 (v0.3 does not, §22). mr-sanders never passes a NaN width (GH6-F2).
- **GH2-1, Embree 4.4.1 under `operator new` failure.** A `new` that fails inside `rtcCommitScene` leaves the thread's allocator cache bound to the scene's allocator, so a later beam build on that thread can crash; some sites of `rtcNewScene`, the BVH build and `rtcNewDevice` keep 1-10 allocations. Only the C++ allocator failing inside Embree reaches this, not budget or monitor refusals, and the library meets its contract at every site. Not reported to Embree, by the user's decision.
- **GH6-F1, a weight of +inf, fixed** (researched): "Core: lookups drop a deposit whose weight is not finite, and pick a photon only with a finite scale". Without FTZ/DAZ in the caller, a Deposited radius (or Global's r0) below about 5e-20 for the cone kernel, 3e-20 for the uniform, overflows the kernel's 1/(πr²); in either mode, so under mr-sanders' FTZ/DAZ too, a Knn time width near 0 overflows the time kernel; and two finite weights can overflow pick's sum. Every lookup now drops a weight that is not finite, and a pick whose scale would not be finite picks nothing (§7: non-finite values become 0), as pbrt-v4's film and mr-sanders' `finite_or_zero` drop non-finite values (`PhotonMap.NonFiniteWeightIsNotVisited`, `OptixTest.NonFiniteWeightIsNotVisited`). A floor on the radius was rejected: it cannot catch the time kernel or the host's weight, and as r → 0 the kernel tends to a Dirac delta, so no finite stand-in is right.
- **GH6-F2, a NaN beam width, fixed**: "Core: a NaN beam width visits nothing, as a zero one". A `CSKBeamQuery` with a NaN `u_width` made `cskBeamMapGather` visit beams with k = NaN, since both of `beam::hit`'s tests, `wr <= 1e-7f` and `length(...) >= wr`, were false for NaN. `beam::hit` now rejects `!(wr > 1e-7f)`, as §7 asks (non-finite values become 0). The C entry, the header's callers and the OptiX programs all share `beam::hit`, and device code has no boundary to refuse at, so `causticskit.h` is unchanged (`PhotonBeams.NanWidthVisitsNothing`, and every eighth query of `test_optix.cpp`'s beam test).
- **GH6-F3, cells without mass, fixed** (researched): "Core: u = 0 samples the first table cell with mass". Once a pair's prior per cell times 1 / (pass + 1) is below FLT_MIN (for 256 cells and 10^4 passes, a weight ratio above about 3e31), `cskGuideUpdate` leaves that pair's cells at 0, and a build alone flushes a pair's row integrals where its prior per cell is below tile_res × FLT_MIN; `sample()` picked such a row or cell at u = 0, with density 0, and `cskGuideLoad` refused the guide's own store. `sample()` now takes the first row and cell with mass at u = 0, as Mitsuba 3's `DiscreteDistribution::sample` starts from its first nonzero bin, and the load accepts cells of 0, not a table without mass. Bits elsewhere are unchanged; mr-sanders returns bucket 0 there (`Math.Cdf1dMatchesMrs`, `Guide.PairsWithoutMassAreLeftOut`). A pair below about 2^-24 of the table's mass still has probability 0, the float CDF's limit, as pbrt-v4's. A floor on the cells or a stricter build rule was rejected: the row integrals divide by tile_res and flush anyway, and a floor that survives gives a power scale near 1e38. pbrt-v4's `FindInterval` rule (`cdf[i] <= u`) is as correct, but changes bits wherever u is a cdf value (2.8% of dyadic points).
- **§18's `FixedSum` line, resolved** (a correctness fix): "Core: FixedSum rounds each term to the nearest 2^-32". A term splits exactly into its truncated integer and fraction, and rounds to nearest, ties to even, so a device and a host in any rounding mode agree. AMBER sums forces in 64-bit fixed point [LGW13], and pmemd.cuda's `fast_llrintf` splits each conversion the same way (Amber22, `ptxmacros.h`:449-468). Each term is mr-sanders' `BeamSum`'s or one unit more (`FixedSum.RoundsWhereMrsBeamSumTruncates`). `cskref` no longer scales the fog's terms, and `cskref fog 64` gives beams / path tracing 1.0000 ± 0.0007.
- **fixA-F1, a stored low word under OptiX.** In `OptixTest.CoreMatchesMrsUnderFastMath`'s fast-math kernel, a `__float2ull_rn` stored as two 32-bit words had a wrong low word in about 113,000 of 2^18 inputs (529:0xffffffff for 529:0xa7480000), though nvcc's PTX is right, so OptiX's compile is suspect. The truncating `FixedSum` and mr-sanders' `BeamSum` compile there to the same pattern, so the old bitwise check probably passed on wrong bits (inferred, not measured). The test now compares the device's `FixedSum`, added to a nonzero sum as a payload's, with the CPU's; mr-sanders' payloads also add before they split, so are probably unaffected. Options: a minimal repro for NVIDIA; mr-sanders' device beam sums checked against its CPU's.
- plan-m5's C2–C8, pending from earlier milestones, are unchanged (C1, `FixedSum`'s truncation, is resolved above): a library visitor for a deterministic GPU full sum (§18); whether a GPU device reads AUTO at creation and on `cskDeviceSetMemoryBudget` (as built) or before every reservation, as mr-sanders' `texture_store.cpp` does; mr-sanders' CPU budget, AUTO with its clamp or 0 (unlimited) as its main has; a beam pass's BVH term (§7); mr-sanders' beam programs, which accumulate in the intersection program and so rely on one call per primitive, which OptiX does not document: kept, or moved to an any-hit with `OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL` (not bitwise); the process-wide `uint32_t` generation counter, which wraps after 2^32 bumps in total; and device-only builds on several GPUs, deferred (no mr-sanders user), where another device's store is refused, not copied peer to peer. plan-m5 recommends deciding the beam BVH term before v0.5.

## 20. Revision 10 changes

What M3 shipped, recorded. The plan was plan-m3, and its records are `out/m3lib/status.md` (the library) and `out/gw/GR/report.md` (mr-sanders), both kept outside the repository. Revisions 8 and 9 record M4 and M5, and revisions 11 and 12 the user's decisions of 2026-12-05 and 2026-12-07 with M6's first session, each on its branch; 10 was kept for this one, which waited for M3's mr-sanders side, so that no record renumbers another.

**Shipped**
- `csk::gpu` (`causticskit_gpu.h`, `.hpp`; §4.2, §6, §8): a GPU device on the host's CUDA context, stream, OptiX function table and allocator; photon and beam maps uploaded from CPU maps under mr-sanders' `BoxAccel`; `gpu::Guide`'s tables and collected feedback; `gpu::Deposits`, a wave's slots compacted in slot order and downloaded into a CPU pass; and the device-only build over deposits [Kern23 §3.5–3.6].
- `csk::optix` (`optix_programs.h`): mr-sanders' photon lookup programs as bodies, a gather by pointer, and the beam sums' payload; the core's launch-param views (`gpu.h`) and `beam::bounds`.
- `cskPhotonMapClear` and `cskBeamMapClear` for CPU maps, and `docs/conventions.md`'s GPU runtime: devices, which calls wait, payloads, pipelines, and the bits under fast math.
- Gates: each item was reviewed and passed on the 4070 and the 3090; "bitwise" holds as docs/conventions.md, "Bits" bounds it (-fmad=false modules). Built on the device, a map finds the CPU map's candidates and their sums bitwise (GL9, `OptixTest.DeviceBuildsFindAsTheCpuBuild`). The kd walk on the device, in a plain kernel and an OptiX raygen, is bitwise the CPU's, and the GAS finds the same candidates and sums (GL10, `OptixTest.KdWalkOnTheDeviceMatchesTheCpuAndTheGas`; Q19). The core functions, photon picks and beam sums are bitwise mr-sanders' under its fast math (GL6b); every GPU allocation, refused in turn, fails cleanly, and every object is released after a sticky fault, on the 3090 (GL11); two GPUs work in one process (GL12).
- From 27e9ceb, the m2-lib tip that deb929a merged, to c233ed8, mr-sanders' pin at GW7: +9625/−277 lines in 87 files, 6523 of the added ones in tests. The runtime is about 2.3 times plan-m3's estimate.
- CI passed at 19f060f, its cuda job included, on every platform at m6-lib c2d4f07 (47825656512), which holds D4, and on Linux with cuda at a28ec31 (47871196560), which holds Q17's outcome. No Windows or macOS job builds the GPU runtime, so it has never been compiled there, nor Q17's headers.
- Version 0.3.0 (§7): `csk::v0_3`, soname 0.3; `CSK_VIEW_VERSION` is 3 (Q17, below).

**mr-sanders on the library** (`opencaustics-m3`, local)
- GW1–GW7 (1bbaf72..4eb5bef, pinned at c233ed8 from GW7) move its time kernel, quantization, MIS and roulette, its GPU photon lookups, beams, guide feedback, guided emission, device deposits and xpu onto the library: −542 lines net, against plan-m3's −525 to −550. Each commit is bitwise against 5dd3702 on the CPU and the 4070, register-gated (no program gained stack or spill) and independently reviewed. GW8 needed no code: the RTX 3090 alone renders the 4070's images, two GPUs render one's (Gate-mgpu bitwise), and xpu passes statistically.
- GX8 times 4eb5bef against 5dd3702, so M2 and M3 together. On the 4070 and the CPU no scene renders slower: four of seven are faster on the 4070, by 2.5–4.3%, and five of six on the CPU, by 3.6–7.7%. Peak host RSS is 0.82–0.96 of 5dd3702's, inside §10's +1% (GX7).
- 4eb5bef ran misc's CPU caustic passes at 1.0225 times M2's (GX9), a step at GW5b, the others within noise (GX10): GCC inlined the dome sampling into an out-of-line `start_photon` clone and copied a `PhotonPath` (GX11). GW10 (3a81081) removes the cost with no library change, bitwise. Of M2's time, misc's passes take 1.0009 [0.9937, 1.0081], and water-caustic's 1.0055 [0.9965, 1.0146], where 4eb5bef's took 1.0212 [1.0073, 1.0353]: both within noise of M2, though GW10's own gain on water-caustic is not resolved (GR C66.3).
- GX12 times `opencaustics-m3`'s tip (37d3592, which takes Q17's outcome, below) against M2's tip (1bbaf72), which the user's rule (below) asks for before mr-sanders' main takes the branch (`out/gw/GX12/result.md` and its check). It has 8 A/A and 16 A/B pairs a scene: GX8's six scenes on the CPU and, on the 4070, caustic-beam-test, volumetric-caustic and vfog (demo_glass_in_fog with volume caustics), the caustic scenes Q17's timing (below) left out. It also measures class960's peak host RSS (classroom at 960×540 on the 4070) in 4 pairs. No test finds M3 slower or larger: of the 18 time tests 4 find it faster and 14 are within noise. On the CPU, misc's caustic passes take 0.9720 [0.9574, 0.9868] of M2's time (Holm p 0.014), where 3a81081's took 1.0009 (above): 37d3592, the one commit between, moves the pin from c233ed8 to a10bf8e, and GX12 does not time it alone. The other five scenes are within noise, their intervals excluding a loss above 1.57% of the caustic passes' time (class) and 2.52% of the render's (wc5m). On the 4070, caustic-beam-test's passes take 0.9904 [0.9713, 1.0098] and its render 0.9797 [0.9646, 0.9950], so the lead across protocols that put M3 without GW3 about 3.5% slower there (GR C27) does not hold at this tip; volumetric-caustic and vfog render faster, at 0.9770 [0.9679, 0.9861] and 0.9870 [0.9779, 0.9962], and their passes are within noise (at most 0.90% slower). class960's peak RSS is 0.9491 [0.9332, 0.9652] of M2's, 53 MiB less.
- Not measured:
  - GX2 and GX3 (the device build's and the kd walk's timings), so plan-m3's Q10 (compaction by default for device builds) and swapping a taken store's arrays back stay open;
  - vfog on the 3090 alone, which would tell `beam_varying` from xpu's split in GX8's report-only xpu set, where vfog took 1.0138 [1.0015, 1.0264] of 5dd3702's time (Holm p 0.12, GR C22);
  - multi-GPU speed, the multi-GPU fault runs, and the AOV gate, whose scene is still not on the machine.

**Q17, decided** (§12; `out/q17/final/result.md` and its check; the tradeoffs' measurement, `out/q17/q17a/r2/n10.md`)
- Q17 reverts the split on a GPU loss outside noise, and the user's rule of 2026-12-06 accepts no slower part without their consent. GX1, GW3 against GW2 on the 4070, found one: water-caustic's summed shade launch took 1.0386 [1.0372, 1.0400] times as long (Holm p 1.2e-18, above its A/A bound of 1.0011). The metric covers GW3 as a whole: the split arrays, 80 registers where there were 78, the record's second fetch and the device-built boxes.
- No render is slower. The upload takes 0.60–0.64 of GW2's host time, which balances water-caustic's loss: it renders at 0.9983. Caustic-beam-test renders 2.5% faster. At four times GX1's samples (report only), classroom's shade is 1.0170 [1.0073, 1.0267] and misc's 1.0149 [1.0020, 1.0280].
- Loading the record beside the node removes none of water-caustic's loss (1.0388 [1.0372, 1.0403] of GW2, 1.0001 [0.9993, 1.0010] of GW3) and about half of classroom's and misc's (report only). A profile of pass 11's map (4.97M photons; ncu, two shade launches; `out/q17/density`, whose check limits it to ncu's clocks) puts the split's extra samples in the intersection program's dependent fetch of the record, yet loading the record beside the node removes that wait and nothing in timed renders. Interleaved 56 B elements, which also remove the second array and that variant's extra record fetches, recover all of water-caustic's loss: 0.9993 [0.9974, 1.0012] of GW2's shade launch over 7 units (`out/q17/ih-time`). So the timed cost is not the wait alone: it lies in the two arrays or in what that variant adds, and the two were not separated.
- **Outcome** (019d859, merged as a10bf8e). A GPU map under an IAS or GAS holds each record and its node in one element, record first (`optix::Photon<R>`); the CPU and a GPU map under no accel keep the split; `CSK_VIEW_VERSION` is 3 (§7). Against M2 on the 4070, water-caustic's shade launch takes 1.0003 [0.9986, 1.0021] and its render 0.9836 [0.9794, 0.9878]; class's and misc's shade launches are unresolved, and their renders are 3.0% and 2.2% faster (§12). mr-sanders takes it in 37d3592, pinned at a10bf8e and bitwise 3a81081's on the CPU and the 4070; the timing ran its code at fbb36ad, before D4's merge.
- The user accepted it on 2026-12-07 with class's and misc's shade launches unresolved and five tradeoffs against e13953b (`n10.md`; at 4.97M `RgbPhoton`s on the 3090):
  - `cskGpuPhotonMapBuildDeposits` under an accel now copies the store's deposits, and into a cleared map takes 1.2 ms (6%) longer; rebuilds are equal or faster, and `cskGpuPhotonMapBuild` equal or up to 5.3 ms faster;
  - a map of 0.9 n uploaded after one of n holds 26.5 MiB more until a clear;
  - a host that walks and traces one map uploads it twice (+265 MiB, +194 ms);
  - a record aligned to 16 B is refused under an accel at compile time, and the kd walk still takes it, until a map carries its record's alignment (Later);
  - `CSK_VIEW_VERSION` goes from 2 to 3, so hosts rebuild (§7).

**D4, decided** (M2's open item, §17; `out/d4/design.md`, `out/d4/zc/measure/result.md` §1, `out/d4/zc/measure-z2r`, `out/d4/mrs-z2r/result.md`)
- M2's 32 MiB chunks failed their pre-registered rule on water-caustic's system time (+0.67 s, 1.3% of its passes), and on 2026-12-06 the user asked for the cost removed before deciding. The cause, measured: mr-sanders makes a new pass every photon pass, so each chunk page is new, and 20 tracing threads fault and zero them at once.
- Two changes remove it (§7). With transparent huge pages, a claim faults its chunk's pages in under the pass's lock (7b3dda7). A photon build reads the pass's segments in place through a run table, with no joined copy but §7's (2670db9); `cskPassCapacity` is unchanged, and maps are bitwise the same.
- In mr-sanders (177 runs, every image bit for bit), no measure is worse than the chunked pin's on any scene, on the CPU or the GPU, and peak RSS is 6–27 MiB below it on every scene. Water-caustic's system time is below the arena storage's: −0.19 s on the CPU (3 reps) and −0.12 s on the GPU (9). One possible cost remains: caustic-beam-test's system time is a mean 0.054 s [0.014, 0.093] above the arena storage's over 9 reps (median 0.063 s, 7 higher, sign p 0.18: within noise by the declared test, though the interval excludes 0), with its wall, pass and CPU time below. These ran library 2921b36, the landed form before its rebase onto 7b3dda7.
- The user accepted the in-place build on 2026-12-06 with its driver-level costs against the chunked pin: the fill 0.14–0.18 s (2–3%) longer for the populate, not visible in mr-sanders' passes; a Knn run's CPU time 0.2–0.8% higher (0.6–2.2 s of 285 s, not stable between sets), likely the gather's run lookup (inferred, not profiled), and not visible in mr-sanders either; and, on hosts whose huge pages are `madvise` or `never`, system time 0.8 s above the arena storage's, where the pin's was 1.9 s above (huge pages off, 2 rounds, report only).

**Amended** (critic G18's list and plan-m3 §1.4)
- §0 and §6: a `PerQuery` map uploads only with `CSK_GPU_ACCEL_NONE`, for the kd walk.
- §4.2: the GPU sketch as shipped, and the threading contract: a GPU guide's `collect` may run during rendering, clears run between passes (19f060f), and calls on one GPU object must not overlap.
- §5: the GPU cull mask stays in M6.
- §6: the hit group is the instance's SBT offset (default 0) plus the ray's; host staging is charged to the parent's budget; the device build takes the store; `Pick` takes 6 payload words or 7, `gather` 2; `optixTraverse` is noted for direct callables; device builds stay on one GPU.
- §7: OptiX's 2^29 primitives per GAS against a build's 2^32 − 1. §8: `CAUSTICSKIT_ENABLE_GPU`, OptiX 7.1 or later, and `CausticsKit::gpu` as an INTERFACE target.
- §11's M3 row and §12's Q17 note.

**Deviations from plan-m3, each stated in its commit**
- GL1 (8beb7de): photon maps, beam maps and guides take generations from one process-wide counter, so a cache keyed on a generation never takes a new object for a destroyed one. Ten map tests and three guide checks that expected consecutive generations now check that each is larger than the object's last; the shared count wraps after 2^32 bumps in all, where each object's own wrapped after 2^32 of its own.
- GL2b (ba84e24): a GPU device retains its parent, which GL2a declined, because Collect and Download charge host staging to the parent's budget (critic G15). The CPU's entry points refuse a GPU device.
- GL3 (21c5c73): `pick` carries a `uint32_t` host word in payload word 5, and any other host type by address in words 5–6 (§6).
- GL4 (721c5db): no separate optix-dev fetch step or cache in CI: the cuda job's GPU configure fetches the sha256-pinned archive, and its clang build takes that copy.
- GL5a (8a3ac9a): OptiX 7.1 at least, since 7.0 names the custom-primitive input `aabbArray`.
- GL5b (3b8bc4b): beam boxes are not clamped to ±FLT_MAX, as mr-sanders' and Embree's are not: `cskBeamMapBuild` refuses any box past 1.844e18, so each is finite.
- GL7 (c42f0c8): `cskGpuGuideGetData` fills the CPU's `CSKGuideData`; there is no `CSKGpuGuideData`. `aim`'s direction and origin, made with `sinf` and `cosf` (2 ulps on the device), are held to a derived bound of the CPU's, not bitwise.
- GL8 (947eb3a): `cskGpuDepositsClear` returns bool, since its memset can fail. Records have the host's size, so compaction is one stable select of slot indices and a gather (117 B a slot, §7). A Download whose pass refuses the append drops the store, where critic G16 kept it, because a failed pass refuses every later append.
- GL9 (6a00481): `cskGpuPhotonMapBuildDeposits` takes the store, beside `cskGpuPhotonMapBuild`, which copies arrays. A position that is not finite is refused (`CSK_ERROR_INVALID_ARGUMENT`), as OptiX documents no box for one. The map has no kd order and no box, and another device's store is refused, not copied peer to peer.
- a0264df: a GPU device's AUTO budget adds what the device holds to plan-m3 §1.4's free memory less 256 MiB, so a device holding memory keeps a new one's room (§7).

**For the user to confirm**
- plan-m3's open questions (§8) but 3, which Q17's outcome answers, taken while the user was away: 1, 2, 4, 5, 7 and 11–13 as planned; 6 answered by GW8's bitwise Gate-mgpu, 15 answered no by GX5b (pinned staging lost to the pageable copy) and 8 moot (the eGPU arrived). Still open: 9 (mr-sanders' beam programs still sum in their intersection programs), 10 (above) and 14 (CI's cuda job now takes 8 min 0 s).
- `gpu::Guide` and `gpu::Deposits` take a `gpu::Device`, the maps a `csk::Device`.
- Launch params as an `extern __constant__` declaration (`docs/conventions.md`), rather than core views without default member initializers (GL3).
- GL1's shared generation counter.
- D4's possible residual, caustic-beam-test's system time (above), and the landed rebase's PerQuery build, likely 0.06 s (2%) slower than the form measured and about 0.66 s faster than the pin's (2670db9; `out/d4/land/README.txt`).
- GX12's bounds as enough for the rule of 2026-12-06: no test finds a part of M3 slower, and a loss of up to 1.57% of a scene's CPU caustic passes or 2.52% of its CPU render is not excluded (above).

**Later**
- The v0.3 tag, after a final all-platforms run; mr-sanders then re-pins to it (GW9). Done 2026-12-07 (§22).
- For the library: a GPU map that carries its record's alignment, so that only a record aligned to 16 B pads its element and OptiX traces it again (Q17); `DeviceMemory::allocate`'s message drops its caller's `what`, and a failed sync names only the CUDA call (GW7). Noted only: CPU maps' arrays in pinned memory, against the eGPU's pageable copies under host load (GX5b), and the deposits' host staging, which never shrinks (GW6).

## 21. Revision 11 changes

The user's decisions of 2026-12-05 and M6's first session, recorded. M6 is not done. The plan was plan-m6 revision 2, and the session's records are in `out/m6/`, both kept outside the repository; `out/m6/status.md` gives every item's state, commits and branches. This is revision 11, not 10, because revision 10 (§20) stays reserved for M3's amendments (GL13), which wait for M3's mr-sanders side, so neither record renumbers the other (plan-m6 D11).

**The user's decisions (2026-12-05)**
- **Q22, closed.** pbrt's default lookup stays `grid`, always, and the fork keeps its `"string lookup"` switch ("Fork should have option to switch obviously though"; §12).
- **SPPM on the GPU, decided** ("2 methods on GPU and 2 on CPU"). M7 offers both styles, classic and photon storing, on the GPU, behind the fork's same `"string lookup"` switch. Each style takes one of §6's two lookup routes, chosen by M7's measurement (§6, §11's M7 row, Q21).
- **M6's aim.** Make the library faster in as many scenarios as possible, first at 512² and up (128² and 256² count as low) and in complex scenes. Small losses at low resolution are acceptable (the user; `out/m6/GI2/logs/r1u-declared.md`).
- **V1's benchmarks.** V1 publishes "benchmarks of our method vs PBRT on the various resolutions and scenes", 512² and up and complex scenes first (§11's M8 row). Unsure whether to add examples or benchmarks, the user said "do what would be principled". So no example is added (`cskref` and the fork show both styles; the GPU's come with M7), and for the complex scenes a rule declared before any scene was inspected picked three public pbrt-v4-scenes scenes, landscape/view-0, contemporary-bathroom and zero-day/frame120, and an independent check agreed (`out/v1bench/selection-declared.md`, `out/v1bench/check.md`). On contemporary-bathroom both library lookups fail C4's threads check, and so does unmodified pbrt-v4, in the same 137,913 pixels as `visiblepoints` (`out/v1bench/gate.md`); whether that matters for V1 is open.

**Shipped**
- "Tests: a fast-math raygen's kd walk finds the CPU's photons at both OptiX levels" (a14c1ab) answers §19's open question, whether a fast-math raygen's kd walk finds the same photons at OptiX's level 0 as at its default. `OptixTest.KdWalkOnTheDeviceMatchesTheCpuAndTheGas` also runs its 65537 queries through `kd_walk.cu` compiled under mr-sanders' fast math, at OptiX's level 0 and its default. Each level must find the CPU's pairs except those with |d² − r²| ≤ 24u·r² (u = 2⁻²⁴), the most that fast math's contractions and its approximate `sqrtf` and division in the cone's weight can move a decision, and its picks must follow the gather's weights. On an RTX 3090 both levels find the CPU's 1,087,563 pairs exactly: no finding. `docs/conventions.md` names the test.

**M6's first item, pbrt-v4's classic-style gap: closed, with nothing landed** (`out/m6/status.md`)
- **Where the time goes.** In the fork's CAUSTICSKIT.md §13, `visiblepoints` trails `grid` on caustic-prism at 128² and at 256² (ρ = 1/4 and 4), and on cornell-glossy at 256² with ρ = 4. A profile of those four and of two 512² controls (a profiling build, 64 iterations on 20 threads; `out/m6/profile.md`) puts 75-107% of the deficit in the photon walk, and there in the kd traversal, whose pops, reach tests and plane splits are 67-79% of the structure's cost. `visiblepoints` pops 10-31 ranges a query, where the grid reads one short list of 7-23 checks. In that build, with GH6-F1's finiteness check (§19), which costs nothing measurable, `visiblepoints` is 0.9-2.2% slower in the four and 3.4-3.5% faster in the controls.
- **Larger leaves** (§5's leaf size; 8 is mr-sanders', unsourced) were the bench's one clear gain: leaf 32 ran 8-13% faster than today's walk on one P-core of the i7-13700H. Three forms were built, each finding the same pairs, and none landed (a fourth did later, §23): each slowed the leaf-8 walk, which mr-sanders' Knn maps and pbrt's `photons` style keep, and plan-m6's rule is that no host's default path gets slower. On a P-core:
  - the leaf marked in its middle node, pbrt-v4's `KdTreeNode` encoding: 8-12% on the classic style's point queries at leaf 8, the only queries its guard timed; on the `photons` style's ball lookups it was within about ±3% over two rounds (D9 in `out/m6/GI2/decision.md` §8);
  - the leaf size carried in the view and read at run time: about 1% on Knn gathers and the `photons` style's ball lookups;
  - a walk instantiated for each build's leaf, chosen once per lookup: 3.7% on ball lookups and 1.2% on Knn picks, and 0.5% on an RTX 3090. The cause is undiagnosed.
- **Other candidates.** In the bench's projection, SIMD leaf scans on Embree's SIMD (Q23) and Embree's `rtcPointQuery` over the visible points' balls close none of the four gaps. Both run behind the runtime's call, which alone costs 9-16%. Per-node boxes for point queries do 1.21-1.33 times today's work in the profile's count model, and a sliding-midpoint tree (§5) does 1.22-1.34 times on cornell-glossy at leaf 8 but 0.83-0.93 times on caustic-prism, where its best projected saving, at 512², is 6.10 ms per iteration against today's tree's 4.49 (`out/m6/GI2m/counts.md`). A structural change or a second CPU structure is revisited only on measured gains at 512² and up (R1-U's 18:45 addendum, `out/m6/GI2/logs/r1u-declared.md`, under the user's priority above).

**Q25** (§12). M6's first session did not measure per-node boxes for `gather_ray`. Neither mr-sanders nor the pbrt-v4 fork calls `gather_ray`, and the query's clip has no source (§18). The shaft's ABBA is dropped (plan-m6 D7). Under the query's radius arm B already runs 2.28-2.75 times slower on the fog's ABBA and 1.56-1.91 times on the shaft's one run (plan-m6 §1.2, row 6), so in our reading the ABBA could not change the decision.

## 22. Revision 12 changes

The user's decisions of 2026-12-07, after a study of Guided ReSTIR FG+'s code and paper [FG+] (records outside the repository, in `oc-work/ext/`, report.md first). This section's last block records that day's two tags, mr-sanders' merge and re-pin, and the fork's 0.3 build.

**The user's decisions (2026-12-07)**
- **Real-time hosts in shader languages are not a target** ("Let's not worry about real time with shaders"). §3.4's DXR and Vulkan bullet now says so, and no longer claims such hosts have the `CSK_HD` kd walk: shader languages cannot compile its C++17 header.
- **Every guiding structure beyond mr-sanders' waits for after v1** ("Apart from atlas, let's postpone additional guiding structs to after v1"). That covers FG+'s guide and its pool of direction maps (§3.4); the study adds a forgetting update to the same list. The user kept CK20's atlas (Q4) in v1 only because it is in mr-sanders ("I'd postpone atlas too but it's in mr-sanders and I'd like to migrate all the caustics stuff out of mr sanders and not have to worry about moving more things out later"). It is not: the header says "4.2 (atlas packing)" (`caustic_guiding.h:6`), but mr-sanders takes only CK20 §4.2's pair importance (eqs. 1–2) as each pair's prior. It stacks a fixed `kGuideRes`² tile per pair as rows (MRS 81275e4, `caustic_guiding.cpp:129`; no branch packs an atlas), which `Pairs` reproduces (`CSKGuideDesc.tile_res`, 16 by default). Told so, the user answered "I do want to explore adding all sorts of guiding structures and just support for things in the library after V1. The emission tree, support for metropolis, VCM, etc". So the atlas waits too and leaves M6's list (§10, §11, §12 Q4), and M9 (§11) and §3.4 hold the rest.

**Why v1's guide is CK20's table** (the user: "I think we tried CK and found our current method better"). In November 2026 mr-sanders measured its solver, CK20's table with a fixed photon count and 16 nearest photons, against Šik25's 4D emission tree, LWPM's histograms [Grit18], the photon counts of Corona [Šik25 eq. 26], LWPM and EAMIS (Grittmann et al., TOG 41(4) 2022), and 8 or 32 nearest photons, in 1/(MSE·t) at equal time on 9 scenes with 4–8 seeds (`caustics-work/HANDOFF.md`, "Part 3"). The bar was to win on most scenes and lose little on any, and none met it: over the whole image the tree, with either weight, won on two scenes (1.7× and 1.2×) and lost 0.70–0.93× on six, and over the caustic pixels it won only on the first (1.9×). CK20's atlas was not among them. These runs are the baselines a post-v1 guide is measured against.

**From the FG+ study, for later milestones**
- **M8's integration guide.** Credit the guide once per lookup (the picked photon's cell, as mr-sanders does), or with `Gather<K>` only the photons the list keeps, so its cost does not grow with the photons collected. FG+ credits each pixel's final reservoirs, after resampling. Crediting every collected photon instead was slightly faster on average (Kitchen ×1.006) but slower where many photons are collected (Block Castle (left), 19.68 ms against Fig. 8's 17.5 ms, ×0.890), with no visible difference [FG+ §6, p.11]. A host that retraces a photon keeps its `Sample` and calls `aim` (or `aim_infinite`) again, which reads only the pair and the sample, so the retrace reuses the original direction and power scale as [FG+ §4.3] requires.
- **M6's GPU cull mask.** The FG+ repository's `PhotonMapper` pass, its Kern23 implementation, marks one byte per cell (`R8Uint`) with plain stores, where the library's mask has a bit per cell (`Source/RenderPasses/PhotonMapper/TraceTransmissionDelta.rt.slang:70-107`, `PhotonMapper.cpp:424-425`); Kern23's Table 4 gives the mask 1.09–1.27× on large scenes and 0.94–0.97× on small caustic scenes, so it stays opt-in.
- **No code is copied.** Its authors' files carry no license of theirs (four carry NVIDIA's Falcor header), and the repository's only grant is NVIDIA's BSD-3 text. Its methods are reimplemented with a citation, as Kern23's are. None of its passes stores photons interleaved or measures layout, so it is no evidence on Q17's GPU layout, which M3's ABBA decides (§12 Q17).

**The two tags, mr-sanders and the fork (2026-12-07)**
- **v0.3** is main's aa946c7, which merges m3-lib's da82fe2 and has its tree; **v0.4** is main's caf2902, which merges m4-lib's 7e1b4e0 and has its tree. They are the first tags since v0.1 and the first under the name CausticsKit; 0.2 has none. Neither holds M5 or M6, which stay on m5-lib and m6-lib (version 0.4.0 too), so M5's fixes (§19) are in no tag. One all-platforms run passed on m6-lib's 9ccbb5d, which holds M3–M6, before both (47924465839, its cuda job at the second attempt, the first cancelled in `apt-get`), then main's own Linux and CUDA run on each merge (47932902119, 47934789153). Locally each tagged tree passes a gcc Release build's tests and, with the GPU runtime, the tests on an RTX 3090; with the RTX 4070 Laptop beside it the two-GPU tests run too, and pass.
- **mr-sanders** merged `opencaustics-m3` into its main (f818b57): bit for bit with main before it (81275e4) on the CPU and the RTX 4070 Laptop in every gate set that ran (the AOV set, xpu and a second GPU did not), and with mr-sanders' path guiding, which 81275e4 made a three-way option, on, auto and off on two caustic scenes, where auto resolves to off, and through auto's pilot on a scene without caustics. It then took the new names and re-pinned to v0.3 (GW9, 58e3504), bit for bit with the merge. Both commits are local to its repository until its owner pushes them.
- **The pbrt-v4 fork** builds against 0.3 (`causticskit` 74c52e1) and renders the five C4 scenes in its `csk/c4/scenes/` bit for bit as it did on 0.2.0, each lookup at one thread and `photons` at the default thread count too. Its `find_package(CausticsKit 0.3)` takes 0.3.x only (§7), so it stays on v0.3 until that line names a later minor and the fork is rebuilt.

## 23. Revision 13 changes

What M6's second session (2026-12-07 and the night after) landed. Its rules and records are in `out/m6/` (`GK1/`, `GK2/`, `BM/`, `prof-mrs/`), outside the repository.

- **`gather` scans ranges of 16 on the same tree (GK1, 2e2a099).** A fourth form of §21's larger leaves, which changes neither the tree nor the view, so `pick`, `gather_knn` and `gather_ray` keep their object code (equal instructions under g++ and clang++ once symbol names are set aside, `out/m6/GK1/objcode/`), the Knn build keeps the leaf-8 walk (its object code was not compared; GK2, below, then changes its radius stage), and mr-sanders, which calls only `pick`, its bits.
  - **The form.** The build stores each range's widest radius on its middle node (`reach_range`) whether or not it splits the range, so a walk may test every node of a range of `Scan` nodes or fewer in place of descending it, for any `Scan` from `kLeaf` up. `detail::walk` takes `Scan` as a template parameter that defaults to `kLeaf`, and `csk::gather` alone names `kGatherScan` = 16 (unsourced).
  - **What a host sees.** The same (query, photon) pairs with the same d² and weights, in another order. A `FixedSum`, or a sum that gives each pair its own accumulator (pbrt-v4's classic style), is unchanged bit for bit; a float sum of one query's visits (the photon-storing style) moves by rounding, a pixel by at most 5.5e-7 of its value on the fork's five C4 scenes at one thread (`out/m6/GK1/landing/images.md`); a `KList` that sees more photons than it holds keeps another sample of them (`docs/conventions.md`, Determinism).
  - **How it was decided.** The bench's guard, declared first, failed for every arm and for its own control (the base's scan written in the arm's form), so it chose no constant, and the declaration stops GK1 there (`out/m6/GK1/declared.md`). GK1b, declared after reading the bench and before any render (`decision.md`), took 16, the one arm below leaf 8 by point estimate in all 36 of its cells, on as a pilot to the in-situ rule declared with the guard: new renders in the pbrt-v4 fork against the library's own base, 64 iterations on 20 threads, A,B,B,A with an A/A pair, to land if no cell's interval is wholly above 1 and a 512² cell is faster with Holm over the four. Going on past the failed guard is the user's to accept or revert (kept: §26).
  - **Measured** (ratio of render times, 95 % intervals; `out/m6/GK1/r5/result.md`). At 512², 12 rounds: caustic-prism 0.9882 [0.9863, 0.9900] classic and 0.9926 [0.9910, 0.9942] photon-storing, both faster with Holm; cornell-glossy 0.9967 [0.9935, 1.0000] and 0.9999 [0.9974, 1.0025]. Below, 8 rounds: caustic-prism at 256² with ρ = 4, 0.9928 [0.9914, 0.9941] and 0.9934 [0.9902, 0.9967]; cornell-glossy at 256² with ρ = 4, 0.9974 [0.9960, 0.9988] and 0.9959 [0.9926, 0.9992]; caustic-prism at 256² with ρ = 1/4, 0.9998 [0.9950, 1.0046] (a session redone once, as declared, for an A/A interval without 1) and 0.9937 [0.9844, 1.0032]; caustic-prism at 128², 1.0042 [0.9996, 1.0089] and 0.9967 [0.9865, 1.0071]. §21's gaps to `grid` in the classic style at 128² and 256² were 0.9-2.2 %; against them the four classic cells here moved by −0.7 % to +0.4 %, two of them resolved (−0.7 % and −0.3 %), so the gaps stand (`grid` was not timed again).
  - **On the device** the same header compiles the walk, and a harness that times kd-walk queries in a CUDA kernel on an RTX 3090 took 0.8449 [0.8442, 0.8456] of the base's time with a pick and a gather a query (the pick does not change) and 0.8322 [0.8319, 0.8326] with ball gathers alone, every result hash equal (`out/m6/GK1/device/result.md`).
- **The Knn radius stage sifts once a candidate and scans ranges of 32 (GK2, 50cdfd8).** `knn_radii` gives each deposit the (knn + 1)-th smallest d² over the map, itself counted, or the cap: a value that depends neither on the order the walk meets the deposits in nor on what keeps the smallest. So the stage changes both, and every radius, map, lookup and image stays bit for bit (`PhotonMap.KnnRadiusIsTheKnnthNeighbour`, mr-sanders' reference radii).
  - **The form.** A full heap's top is replaced by one sift down (`replace_top`; Python's `heapq.heapreplace`, FAISS 1.8.0's `heap_replace_top`) where `std::pop_heap` and `std::push_heap` sifted twice, and the walk scans ranges of `kKnnScan` = 32 nodes (GK1's `Scan`; unsourced). `time_widths`, the timed deposits' stage, is unchanged. No header, tree, view, ABI, memory or device change.
  - **How it was decided** (`out/m6/GK2/declared.md`). Twelve arms were screened on `csk_bench`'s Knn builds: Jensen's heap, the one-sift heap, nanoflann's sorted array and FAISS's reservoir, each at scan 8, 16 and 32. The sift is worth about 15 % of the stage there and the scan 5 % more; the reservoir is slower than the heap, and a first bound seeded from the query's own range (Dobson and Blelloch 2021's upward search, arXiv 2111.04182) gains nothing. In situ, mr-sanders 58e3504 on v0.3 with the arms in one binary, six rounds on five renders (four scenes, one of them also rendered on the GPU): the one-sift heap at scan 32 has the lowest geometric mean of the stage's time, 0.735 of the base's (0.762 at scan 16; the sorted array at 16, 0.785), every image and count equal.
  - **Measured** (mr-sanders on v0.3 against v0.3 with the change, A,B,B,A, six rounds on each of the five renders; ratios with 95 % intervals, `out/m6/GK2/confirm.md`). The stage takes 0.7794 [0.7756, 0.7833], 0.8240 [0.8116, 0.8365], 0.7352 [0.7188, 0.7520], 0.7388 [0.7177, 0.7605] and 0.7649 [0.7435, 0.7868] of the base's time on the five, each faster with Holm; the caustics passes 0.904-0.986, every interval below 1; the render 0.9725 [0.9682, 0.9768], 0.9922 [0.9886, 0.9959], 0.9626 [0.9556, 0.9696], 0.9601 [0.9527, 0.9675] and, where the stage is 2.5 % of it, 1.0027 [0.9949, 1.0106]. Every image and count is equal in 60 of 60 runs. The rule asked for the stage faster on three of the five and no interval of the passes or the render wholly above 1.
  - **Small maps.** `csk_bench`'s Knn builds of 10^4 and 10^5 deposits, on one thread and on all, against the base and its shuffled twin, three rounds: 0.66-0.81 of the stage's time and 0.72-0.87 of the build's in all sixteen cells, each faster by more than its A/A spread (`out/m6/GK2/small.md`).
  - **Not timed: a map whose cap binds.** There the heap never fills, so the change is the scan alone under a fixed bound, which GK1's bench did not settle at 32. In every map counted (the four CPU renders' and the bench's of 10^6 deposits) the share of searches that ended at the cap is 0.0000.
  - **Not built: SIMD node tests for this stage.** An AVX2 prototype over a packed copy of the positions was 1.5 % below the landed form in situ.
- **Measured and not landed** (`out/m6/BM/`, `out/m6/prof-mrs/`): where mr-sanders' time in the library goes, and what was tried on the largest share.
  - **The lookup clock.** With `csk::pick` and the beam gather timed by thread time inside mr-sanders (one run a scene), the beam gather without the host's visits is 44 %, 36 % and 22 % of the CPU time of mr-sanders' camera paths on the three scenes with beams, and `csk::pick` 5-12 %. That total is its stage breakdown's, which leaves out the caustics passes; of the whole process's CPU time the beam gather is about 37 %, 23 % and 7 %. The clock does not time the Knn radius stage, which is 2.5-15 % of the render's wall time on GK2's five renders (`out/m6/GK2/confirm.md`).
  - **Beam axes kept by the map (BM1): its rule said no.** A 16 B unit direction and length a beam in place of a square root and a division a candidate, every hit unchanged. A,B,B,A, six rounds: 0.9800 [0.9750, 0.9851], 0.9909 [0.9830, 0.9989] and 1.0034 [0.9984, 1.0084] of the render's time on the three scenes with beams, and 1.0042 [1.0017, 1.0068] on a scene with none, where no line of the change runs. The rule needed two of the three faster with Holm; it got one.
  - **Sub-beams** (Jarosz et al. 2011 §8.3 splits beams to about unit aspect ratio for its BVH; SmallUPBP's `chopUpBeam`, in an Embree path it ships switched off, and Tungsten's `insertDicedBeam` split them too; read at their sources, `out/m6/BM/sources.md`) were not pursued. mr-sanders' beams are about 12-15 radii long; pieces of 8 radii remove 7-27 % of a gather's candidates, and in a prototype whose piece path costs 7-15 % by itself the library's part of a gather moved by −3 % to +11 % (one run a setting; 10 % faster on one scene with the cylinder's box, the other two within 3 %). Shorter pieces add primitives faster than they remove candidates.
  - **The cylinder's box** in place of the segment's box grown by the radius (SmallUPBP's `PhotonBeam::getAABB` and `getSegmentAABB`) takes 6-9 % off the library's part of a gather. Not landed: `beam::bounds` is mr-sanders' bit for bit and GPU hosts build their AABBs from it, and `beam::hit` accepts, for rays nearly along a beam, closest approaches that its own rounding puts past the beam's end, which today's box still meets and the cylinder's does not: up to 1 in 800 accepted pairs for nearly parallel rays from far origins, the worst 0.6 radii past the box (`out/m6/BM/boxcheck.txt`; rays at general angles from far origins show a like rate with all but one of their worst gaps under 1e-10 radii, so the count includes the check's own rounding). The user's to decide.
  - **A BVH of the library's own** from Embree's builder (`rtcBuildBVH`), in place of a scene's user geometry, which costs a callback a candidate. Walked by scalar code it gains nothing on the scene with the most candidates and takes 27 % off the library's part on the one with the fewest. With nodes of eight boxes and leaves of eight beams side by side, tested four lanes at a time (SSE2), the library's part of a gather falls 33-39 %, and eight at a time (AVX2) 45-46 %, every image bit for bit (prototypes, one run a setting). BM2 (`out/m6/BM/declared-bm2.md`) is that form at the library's own instruction set, for a branch of its own, `m6-bm2`. It is not part of this revision, and merging it is the user's decision: it changes what `CSKBeamMapDesc`'s Embree fields mean, compiles Embree's SIMD headers into the runtime and replaces Embree's traversal with the library's own.

## 24. Revision 14 changes

What BM2 changes (`out/m6/BM/declared-bm2.md`, outside the repository). It is on its own branch, `m6-bm2`, and merging it is the user's decision: it changes what `CSKBeamMapDesc`'s Embree fields mean, compiles Embree's SIMD headers into the runtime and replaces Embree's traversal with the library's own.

- **The beam gather walks a BVH of the library's own (BM2, b41cd0e).** It ran `rtcIntersect1` on an Embree scene of user geometry, which costs a callback a candidate and tests one beam at a time.
  - **The form.** `rtcBuildBVH` (Embree's binned SAH at `MEDIUM` and `HIGH`, its Morton builder at `LOW`) over `beam::bounds` builds nodes of eight children's boxes and leaves of up to eight beams side by side (origin, unit direction, length, radius, index), with Embree's own settings for such leaves (`BVHNBuilderSAH<N, TriangleM>`: the SAH's block and the least leaf are M). `gather_beams` walks it with a stack. A node's eight boxes take the slab test, with Embree's `rcp_safe` reciprocal and the far side grown by 1 + 2γ₃ as in pbrt-v4's `Bounds3::IntersectP`. A leaf's beams take `beam::hit`'s operations lane for lane, with its comparisons' behaviour on a NaN, so a lane passes exactly when `beam::hit` accepts and its `CSKBeamHit` is the same floats (`PhotonBeams.GatherMatchesBruteForce` and its `OnAxes`, `OnTies` and `InFtz`); the beam's unit direction and length are the build's, made under FTZ/DAZ (`docs/conventions.md`). `beam::hit` and `beam::bounds` are unchanged, and device code with them.
  - **The build's floating-point mode.** `rtcBuildBVH` runs in its caller's mode, where `rtcCommitScene` sets FTZ/DAZ and hands them to its tasks in an isolated TBB context (Embree's `Scene::commit`). The build does the same with its task's mode (§5), in a context bound to the caller's, so a cancelled caller still stops it. Without the mode on the workers Embree's SAH build of 10^6 boxes took 135 ms on 20 threads (6 P and 8 E cores) and 255 ms on one; with it, in a context bound to the caller's, 26.5 ms on 20 (`out/m6/BM/diag/output.txt`). The first form left it out and its builds on all threads took 1.9 and 3.2 times the scene's in `csk_bench` (`bench-first.md`, the declaration's Amendment 2). A `HOST` runtime hands the mode the same way from the host's thread: for that alone it links oneTBB, where its Embree is a TBB one (`EMBREE_TASKING_SYSTEM`) and CMake finds oneTBB. Without the context the build's speed depends on the mode its calling thread had when oneTBB first ran on it (136 ms where the mode was set later, 27 ms where earlier: `MODE=1` and `16` there); with it, 26.5 and 26.6 ms (`MODE=3` bound, and `8`, a thread of a host's own).
  - **SIMD.** Embree's `vfloat` and `vbool` (`third-party/embree`, §5) at the library's own instruction set: four lanes a test at SSE2 or AArch64's NEON, eight where the library is compiled for AVX. One object and no dispatch. A leaf is aligned for its lanes, so MSVC's C4324 (a struct padded by `alignas`) is off for the library's sources.
  - **What a host sees.** The same beams with the same hit floats, in the tree's order in place of Embree's (neither is specified, `docs/conventions.md`). `CSKBeamMapDesc.rtc_scene_flags` applies to a timed build's scene only, which is freed once the time widths are set, so `RTC_SCENE_FLAG_COMPACT` no longer changes what a map keeps. `rtc_build_quality` `HIGH` builds as `MEDIUM`. `cskBeamMapGather` refuses an origin or direction past ±1.844e18, Embree's range for a ray (`RayK::valid`), where it took any finite one. The bound is inside where anything breaks: from six times it `beam::hit`'s dot of a direction and an origin overflows, and the NaN that follows passes its tests; past 1/`FLT_MIN` a direction's reciprocal is 0 under FTZ, the slab test of a node's empty slot then a NaN that x86's `min` and `max` let pass, so the walk read a null child (the review's M3; `PhotonBeams.GatherMatchesBruteForceInFtz`, and the fuzzer gathers in both modes). No ABI change.
  - **Memory** (§7, `out/m6/BM/beambytes-*.txt`, `beamcap-*.txt`). At `MEDIUM` and `HIGH` the BVH keeps 59–64 B a beam where the scene kept 70–80 B, and every `RgbBeam` pass filled to its derived capacity builds. At `LOW` it keeps 87–95 B where the scene kept 25–34 B, and two of eight such passes no longer build, nor do the three of eight passes of beams without a record that built at `LOW` alone (§7): a tradeoff for the user to accept, since `LOW` was the setting that saved memory.
  - **Measured in situ** (`out/m6/BM/insitu4.md`; the rule declared before any timed run, with three amendments: the third runs both timed parts again on the form as committed, after the review's fixes). mr-sanders 58e3504 on v0.3 against v0.3 with the change, A,B,B,A, six rounds: the render takes 0.8180 [0.8116, 0.8244] of its time on the water caustic of 5·10^6 photons, 0.8978 [0.8920, 0.9037] on the volumetric caustic and 0.9645 [0.9598, 0.9691] on the beam test, each with Holm; 0.9937 [0.9835, 1.0041] on the volumetric caustic rendered on the GPU, where the map is built and never gathered, and 1.0035 [0.9958, 1.0113] on the control without beams. Every image is the base's bit for bit. mr-sanders builds the library at its default flags, so these are four lanes a test. The session before the fixes (`insitu3.md`): 0.820 [0.814, 0.827], 0.898 [0.896, 0.900], 0.960 [0.955, 0.964], 0.996 [0.990, 1.001] and 1.002 [0.997, 1.008].
  - **Beside the rule, unexplained.** Identical code differs by about 1 % between two binaries on this machine. The Knn radius stage, which the change does not touch, is 1.000–1.024 of the base's in all fifteen estimates of the three sessions. In the two before, three of ten intervals lie wholly above 1 (1.024 [1.008, 1.039] and 1.015 [1.001, 1.030] on the water and volumetric caustics of the first, 1.012 [1.010, 1.014] on the beam test of the second); in this one every interval holds 1. The control's CPU time is 1.0096 [1.0008, 1.0185] here while its render time holds 1. The GPU scene's CPU time, 1.009 [1.001, 1.017] the session before, is 1.003 [0.994, 1.012] here over the five rounds after a first run that filled a new build's OptiX cache. The beam map's build time in situ was not compared: the runner does not record it (the change's alone, untimed: 2–3, 7–9 and 16–20 ms a render), and `csk_bench`'s rows below stand for it.
  - **Guards** (the user's rule of 2026-12-06, no part slower). `csk_bench` against 38e4198 with the bench's new rows, and a relinked twin of the base for the A/A spread. Built for the machine and so at eight lanes (`bench4.md`), a build takes 0.41 and 0.46 of the scene's time on one thread and 0.12 and 0.26 on all threads (10^4 and 10^5 beams), and a gather 0.47 and 0.37; at the library's default flags and four lanes (`bench5.md`, added to the declared guard), 0.41 and 0.44, 0.13 and 0.30, and a gather 0.61 and 0.48. Every declared row passes. Before the review's fixes, against de4b41a (`bench2.md`, `bench3.md`): 0.39 and 0.45, 0.12 and 0.25, 0.48 and 0.37; and 0.39 and 0.45, 0.13 and 0.31, 0.62 and 0.48. Bytes: under **Memory**.
  - **What got slower or larger, for the user to accept with the merge.**
    - *A timed pass's build.* It commits Embree's scene for the time widths, as before, and now builds the BVH as well: 1.018 of the base's time for 10^4 beams on one thread when built for the machine, and 1.021, 1.006 and 1.033 at default flags (10^4 on one thread, 10^5 on one and on all); the other four of `beams/build_timed`'s rows are inside their spread. The time widths' point queries are nearly all of such a build, before and after: 103 ms for 10^4 beams and 3.1 s for 10^5 on one thread, 0.27 s for 10^5 on all.
    - *`LOW`.* 87–95 B a beam where the scene kept 25–34 B (**Memory**). Its build takes 0.11–0.21 of the scene's at `LOW` (`beams/build_low`, all eight rows) and is still the BVH's shortest: 0.37 against 1.77 ms at `MEDIUM` for 10^4 beams on one thread, 4.1 against 22 ms for 10^5.
    - *A runtime that links no oneTBB, against a TBB Embree* (above): the scene's build set the workers' mode itself, and `rtcBuildBVH` does not.
    - *Seen in situ beside the rule* (above).
- **Embree's SIMD headers are vendored (4ffe38a).** `third-party/embree` holds the headers of `common/simd` of v4.4.1 and the five of `common/math` and `common/sys` they include, unmodified, with Embree's `LICENSE.txt`, as Open PGL vendors them. They are Apache-2.0 and are compiled into the runtime's beam gather (`NOTICE`, `README.md`); the library's objects define no `embree::` symbol.
- **Not in this revision.**
  - Eight lanes behind run-time dispatch for hosts built at SSE2 (§5 SIMD). With the gather's object alone compiled for x86-64-v3, the library's part of a gather under mr-sanders' lookup clock is 2.8, 1.2 and 0.47 µs on the three CPU scenes, between runs at SSE2 of 3.2–3.6, 1.4–1.6 and 0.51–0.57 (untimed, one batch, `out/m6/BM/lanes-*.txt`).
  - The cylinder's box and sub-beams (§23).

## 25. Revision 15 changes

What BM3 changes (`out/m6/BM/declared-bm3.md`, outside the repository). It is on its own branch, `m6-bm3`, on `m6-bm2`; merging either is the user's decision.

- **The beam gather's eight lanes are picked at run time (BM3, 3165e72).** Revision 14's gather tests eight lanes only where the library is compiled for AVX. A host that ships one binary for every x86-64 CPU builds at the default flags and got four.
  - **The form** (plan-m6 D4). On ELF x86-64 with GCC or Clang, `src/beam_gather.cpp` is compiled a second time with `-march=x86-64-v3`, its definitions in `detail::v3` (`src/isa.h`, `cmake/CausticsKitIsa.cmake`), with the library's own macros, directories and options, `-ffp-contract=off` among them, so a lane's floats are the first object's. A device keeps its CPU's psABI level, counted from CPUID and XGETBV as glibc's `get-isa-level.h` counts it (mr-sanders `core/x86_level.h`), and a beam map of a device at level 3 or more gathers with the second object, unless the library's own flags already give eight lanes.
  - **Why the second object is renamed apart.** The link keeps one out-of-line copy of an inline function for all its callers, so a copy compiled for AVX2 can serve code that runs on a CPU without it (Tallam, "COMDAT Safe Module Level Multi versioning", gcc-patches 2015; mr-sanders b363f44 met it as a SIGILL). The variant links as one object whose code COMDATs `cmake/CausticsKitIsaPrivatize.cmake` renames `<name>.csk_v3`: mr-sanders' `IsaPrivatize.cmake` with two fixes the review found (a constructor of priority 0, which Clang's TSan registers, is the implementation's like those up to 100; LLVM's `readelf` calls a group that is no COMDAT "(unknown)"), which also fails the build on what could still run on every CPU (a constructor, an IFUNC, shared data pointing at renamed code, LTO bytecode).
  - **Where it is not built.** Off ELF, off x86-64, in 32 bits, with MSVC, without `readelf` and `objcopy` (binutils' or LLVM's), and before libstdc++ 13, whose `<iostream>` (Embree's SIMD headers include it) gives every object a constructor: there the build is revision 14's, one object at the compiler's flags, and on x86-64 the configure says why. `CAUSTICSKIT_ISA_DISPATCH=OFF` gives the same anywhere. §5's SIMD item had asked for dispatch on every platform by per-ISA namespaces alone; that is the form the renaming exists to make safe, so x86-64 hosts on Windows and macOS still choose their lanes with their compile flags (AArch64's NEON is four lanes whatever the flags). How large the hazard is for this kernel: in optimised builds with GCC and Clang nothing of the library's is renamed, since every shared inline function is inlined into the kernel (under ASan the script renames the sanitizer's module constructors alone), and namespaces alone would have given the same object. An unoptimised build renames five functions (`std::sqrt(float)`, `std::abs(float)`, `detail::max<float>`, `detail::clamp<float>` and `csk::time_kernel`), each compiled with VEX encodings in the variant and, without the renaming, a copy the link may keep for every caller. So the choice is ELF alone and safe at any optimisation level, or every platform and safe where everything inlines. Open, for the user (§26).
  - **What a host sees.** Nothing: the same tree, beams, hit floats and visit order, the same bytes. No ABI change, no environment variable and no descriptor field.
  - **Tests.** `PhotonBeams.OwnObjectMatchesBruteForce` (`csk_beams_tests`, which reaches the device) lowers a device's level and runs the three brute-force checks on the library's own object, which a device of a level-3 CPU no longer picks; `csk_tests` runs them on the object it does pick. CI's `host` lane configures with the option off, so one lane runs every beam test on the four-lane object, the one Windows hosts and older CPUs run.
  - **Measured in situ** (`out/m6/BM/bm3/insitu2.md`; the rule declared before any build of the change, with one amendment, which runs both timed parts again on revision 14's final form). mr-sanders 58e3504 on v0.3 with revision 14 against the same with this change, A,B,B,A, six rounds: the render takes 0.9515 [0.9437, 0.9593] of its time on the water caustic of 5·10^6 photons, 0.9715 [0.9666, 0.9766] on the volumetric caustic and 0.9914 [0.9884, 0.9944] on the beam test, each with Holm; 0.9900 [0.9765, 1.0036] on the volumetric caustic rendered on the GPU and 1.0041 [0.9986, 1.0096] on the control without beams. Every image is revision 14's bit for bit. The first session, both arms built before revision 14's review fixes (`insitu.md`): 0.951 [0.941, 0.962], 0.972 [0.964, 0.981], 0.988 [0.984, 0.992], 0.990 [0.982, 0.999] and 1.002 [0.997, 1.006].
  - **Beside the rule, unexplained.** Nothing of the change runs in the GPU render, which builds the map and never gathers, yet it is below 1 in both sessions: 0.9951 [0.9911, 0.9991] in the second once its first round is left out (a new build's OptiX cache and the session's first GPU run). The beam test's caustics stage, untouched too, is 0.9933 [0.9889, 0.9977]: 33 of the 56 ms a render that the beam test gains, so most of its 0.9914 is this offset and the rule rests on the two caustics, whose caustics stages hold 1 (1.0017 [0.9923, 1.0113] and 0.9940 [0.9845, 1.0035]) while their renders gain 308 and 125 ms. Two binaries differ by about half a percent on identical code here, as revision 14's did the other way (§24).
  - **Guards.** `csk_bench` at the library's default flags against revision 14, with a relinked twin of it for the A/A spread (`bench2.md`): a gather takes 0.772 and 0.774 of revision 14's time (10^4 and 10^5 beams); builds, the same code in both, 0.74–1.02, each inside its spread. Configured with `CAUSTICSKIT_ISA_DISPATCH=OFF`, which is what every platform without a variant builds (`bench-off.md`): a gather is 1.002 and 0.998 of revision 14's, inside the spread, so the map's pointer to its gather costs nothing measurable; a CPU below x86-64-v3 on Linux runs that object through that pointer. Bytes a beam: the same tree (`beambytes-note.md`: the table is revision 14's but for one allocator block's variation between builds in its small rows, which two runs of one binary show as well). The runtime grows by the variant's 3.4 kB (`variant-size.txt`). Nothing got slower.

## 26. Revision 16 changes

The user's answers of 2026-12-08 to what §23–§25 left open, and what followed. BM2 (§24) is kept. The code is on its own branch, `m6-bm3-allplat`, on `m6-bm3`; its records are in `out/m6/BM/bm3x/`, outside the repository.

- **GK1 stays (§23).** Asked whether to accept going on past the failed guard, the user had it decided on principle (`out/m6/GK1/decision.md`). The bench's guard failed its own control, and the decision reads such a bench neither for the change nor against it. That is this plan's conclusion; the paper it leans on says less: a failed control "would indicate bias" in the procedure and "does not identify what form of bias is operating" (Lipsitch, Tchetgen Tchetgen and Cohen, "Negative controls: a tool for detecting confounding and bias in observational studies", Epidemiology 21(3), 2010). The in-situ rule was written before any timing and ran on renders made after the bench was read, which is what makes a test of something a first look suggested (Nosek et al., "The preregistration revolution", PNAS 115(11), 2018), and it passed as written. 16 is an ordinary bucket: Friedman, Bentley and Finkel ("An algorithm for finding best matches in logarithmic expected time", ACM TOMS 3(3), 1977) found the gain over one record a bucket "approximately constant for bucket sizes from 4 to 32" (their preprint, SLAC-PUB-1549, p. 19), and their comparisons use 16. No interval is wholly above 1, so the user's rule of 2026-12-06 holds, and one commit reverts it. A host render whose interval lies wholly above 1 would reverse it. For the method: a guard's control runs first, and a guard that fails it is replaced before any arm is read.
- **The x86-64-v3 object on macOS.** The user wants the pick of §25 on every platform, not on Linux alone.
  - **The form.** On macOS for x86-64 with Clang (by `CMAKE_OSX_ARCHITECTURES` where it is set; a universal build compiles once for both architectures and has none; a cross build from Apple silicon is untried, and so is LLVM's own Clang, which the condition admits beside Apple's), `src/beam_gather.cpp` is compiled a second time with `-march=x86-64-v3`, in `detail::v3`, as on ELF. Nothing renames the object. It is what Embree, Open PGL, Cycles and Skia ship on every platform, a source at other flags whose shared inline functions must all be inlined, and here every build checks that they were: before the library links, `cmake/CausticsKitIsaCheck.cmake` fails unless each symbol the object defines for other objects names `detail::v3`, which no object at other flags defines (`nm`), and it has no section of constructors or destructors, which would run on every CPU (`objdump`: `__mod_init_func`, `__init_offsets`, `__mod_term_func`; a listing without a `__text` section fails too, so each build shows the listing was read). An object that passes gives the link nothing to keep for another caller, in any order of linking, static or shared. The address and thread sanitizers and the fuzzer give an object a constructor, so under the library's options for those the configure makes no variant and says so; a host's own such flags, or coverage or profile instrumentation, stop an optimised build at the check, whose message names the option that turns the variant off.
  - **Debug.** Nothing inlines there, so in `Debug`, and with no configuration, the variant gets no `-march`: the library's own code a second time, four lanes wide, in an object the check need not read. Embree optimises its Debug builds instead (`common/cmake/gnu.cmake:75`, `clang.cmake:127` at v4.4.1); a host's Debug build of this library stays unoptimised. Any other configuration that does not optimise fails at the check, which names the function and the option.
  - **Why not renamed, as on ELF.** No production library renames on Mach-O. Apple documents hiding a prelinked object's symbols (`ld -r` with `-exported_symbols_list`, `ld(1)`; `nmedit(1)`), but ld64 refuses to export a hidden symbol in that mode (`src/ld/Resolver.cpp`, "cannot export hidden symbol"), and the library's visibility preset makes the kernel one; for the newer linker there is the man page alone. **Why not unchecked.** Embree's own guard is the link's order ("You have to link these libraries in exactly this order of increasing ISA", its README), and on macOS it refuses the case, without a stated reason: "Using Embree as static library is not supported with AppleClang >= 9.0 when multiple ISAs are selected" (`CMakeLists.txt:518`). Blender shipped that crash (007e90e8, 2020: "Embree static library linking can mix up SSE and AVX symbols, causing crashes on macOS systems with older CPUs that don't have AVX").
  - **Seen on an Intel Mac** (GitHub's `macos-15-intel`: an i7-8700B, Apple clang 17.0.0; `mac2.log`, a probe of a76f14b: this code before its review, when the check read symbols alone). In `RelWithDebInfo` and `Release` the variant's object defines one symbol for others, `detail::v3::gather_beams`, and the check passes; its disassembly has 161 lines that name a YMM register, the library's own object none. All 185 tests pass in `RelWithDebInfo`, `PhotonBeams.OwnObjectMatchesBruteForce` among them. In `Debug` both objects define the same five inline functions beside the kernel (§25's five), at the same flags, neither names a YMM register, and the 34 beam tests pass. Built with Ninja Multi-Config; the Xcode generator is untried.
  - **Seen here** (`local-5/`): the ELF path's compile command for the variant is §25's, to the byte, with GCC and Clang, so its measurements stand. With the check's path forced on ELF, and ELF's `.text` listed under Mach-O's name for it, it passes in `Release`, `RelWithDebInfo` and `Debug` with both compilers and refuses a `RelWithDebInfo` build at `-O0`, naming the first function left out of line. On Mach-O objects made here by Clang for that target (`macho.out`): an object of the kernel's shape passes, with the undefined-behaviour sanitizer too, which adds nothing; a constructor function, a namespace's initialiser, and the objects of the address sanitizer, the thread sanitizer, the fuzzer and `--coverage` are refused by their section; a shared template, a template of `detail`'s own over a `v3` type, and the object of `-fprofile-instr-generate`, by a name; and a tool in `objdump`'s place that lists nothing is refused.
  - **ELF, several configurations in one build tree.** §25 wrote one renamed object for all of them; each has its own now (`causticskit_v3-<configuration>.o`; `local-5/`: `Release`, `Debug` and `Release` again with Ninja Multi-Config, each library holding its own).
  - **Not timed.** No Intel Mac is at hand and CI's is shared. The source and the flag are §25's.
  - **CI.** The `macos` job, run by hand with the other platforms, gains an x86-64 leg that builds everything, with Ninja for one configuration, fails if the variant's object is not there, and runs the tests the arm64 leg runs. Homebrew's headers are under `/usr/local/include` there, a directory CMake never passes as a system one, so that leg does not build with warnings as errors.
- **With MSVC there is no variant, and the configure says why.** The same check, read with `dumpbin`, on the same source at `/O2 /arch:AVX2 /GL- /Zc:inline` (MSVC 19.44; `win1.log`). The variant's object defines, beside the kernel, three functions under names the library's own object defines too: `std::time_get<char>::_Getvals<wchar_t>` and `std::time_get<wchar_t>::_Getvals<wchar_t>`, which MSVC's `<iomanip>` instantiates in every object that includes it, as Embree's `common/sys/platform.h` does, and the compiler's vector constructor iterator, for an array of SIMD values. A fourth, the default constructor of `embree::vfloat_impl<8>`, is `__forceinline` in Embree and out of line all the same. The link keeps one of each pair for both callers ("Any section that defines the same COMDAT symbol can be linked; the rest are removed", PE format), which is Dawson's "VC++ /arch:AVX option – unsafe at any speed" (2016). MSVC has no tool that renames them, `__forceinline` promises nothing ("you can't force the compiler to inline a particular function, even when using the `__forceinline` keyword", `/Ob`), and the first two are not the library's to inline. clang-cl compiles the same headers and is untried. So a Windows host has the lanes of its compile flags, as before: eight where it builds the library with `/arch:AVX2`, for CPUs that have it.
  - **What could give Windows the pick; the user's to choose.** (a) The ELF method on COFF: rename the variant's shared COMDATs with `llvm-objcopy --redefine-sym`, which LLVM implements for COFF (`llvm/lib/ObjCopy/COFF/COFFObjcopy.cpp`). The same guarantee by the same means; no project was found that does it, and it needs LLVM's tools beside MSVC. A first spike of it built, linked and passed the beam tests (`win2.log`); §27 builds it, on the branch `m6-bm3-windows`. (b) The variant in a DLL of its own, compiled wholly with `/arch:AVX2`: Dawson's "one way to use /arch:AVX without gross hackery". A second binary to ship for 3 kB of kernel, and none for a static build. (c) Per-file flags unchecked, as the four libraries above ship: the crash Dawson reports of Chrome and Blender fixed in 007e90e8, on the CPUs a host tests least. (d) Embree's headers changed until nothing shared reaches the object: they are vendored unmodified (§24), and the compiler's own helper shows the list is not the headers' alone.
  - **Seen in the same run, not this change's.** A Windows `Debug` build, which CI never made, fails `Beams.CommitIsALibraryTask` (`tests/test_beams.cpp:941`: two thread ids where one is expected). Open.

## 27. Revision 17 changes

§26's first way to give Windows the pick, built. It is on a branch of its own, `m6-bm3-windows`, on `m6-bm3-allplat`, because no project was found that renames on COFF: whether it lands is the user's decision. Records in `out/m6/BM/bm3x/` (`win2.log` to `win5.log`, `coff-local.out`, `review-win-1.md`, `review-win-2.md`), outside the repository.

- **The x86-64-v3 object with MSVC, its shared functions renamed by LLVM's objcopy.**
  - **The form.** With MSVC, `src/beam_gather.cpp` is compiled a second time with `/arch:AVX2`, in `detail::v3`, with `/GL-` and the four macros Embree's own build gives MSVC for the levels below AVX (`common/cmake/msvc.cmake`, `FLAGS_AVX2`). `cmake/CausticsKitIsaPrivatizeCoff.cmake` then writes each of the variant's objects again with the functions of its shared code renamed `<name>.csk_v3`, and the library links that copy: §25's renaming, on COFF. Shared code is a COMDAT the link may replace by another object's: every section with the COMDAT flag but those of the selections "no duplicates", which a function of its own section has under `/Gy`, and "associative", which a function's unwind and debug records have (PE format, COMDAT sections). Each object is renamed by itself, so the suffixed names are shared among the variant's objects and with nothing else. Data stays shared, as on ELF.
  - **What it refuses**, failing the build, its own messages naming the option that turns the variant off: an object that is not COFF (`/GL`, LTO); shared data with a relocation into the object's code, renamed or not, by any symbol of it, such as an inline class's vtable, since the link may keep that copy for every caller; a weak external whose default is in the object's code, since the alias keeps its shared name and the link may give every caller the variant's default (the Microsoft ABI's vector deleting destructor as Clang emits it; `lld-link` refuses the pair or binds the base object's callers to the AVX2 copy, by the first review's reproduction); a `.CRT$X` section, an initialiser or terminator, which runs on every CPU; and a listing it cannot account for: one where the symbols it read are not the header's count, a symbol lacks its name, section or class, the relocations are not the sections' counts, a weak external has no default, or a COMDAT section has no named selection. Symbols are told apart by their index, not their name. After the renaming it reads the object again and fails if a function of shared code is left without the suffix.
  - **The tools** are `llvm-readobj` and `llvm-objcopy`, as ELF's are `readelf` and `objcopy`: looked for in Visual Studio's Clang tools, beside the compiler (`VC/Tools/Llvm/x64/bin`), and on the `PATH`; `CAUSTICSKIT_LLVM_READOBJ` and `CAUSTICSKIT_LLVM_OBJCOPY` name them otherwise. Without them there is no variant, as before, and the configure says so. clang-cl is untried and has none.
  - **Every configuration**, as on ELF: nothing rests on inlining, so `Debug` has the eight lanes too.
  - **The CPU's level** is read with MSVC's `__cpuidex` and `_xgetbv` (`src/isa.h`): the same bits.
  - **Seen with MSVC 19.44** (GitHub's `windows-2022`, the Visual Studio 17 2022 generator, warnings as errors; `win5.log`, a probe of this code, 3633d10, and `win4.log`, 6074a4c, the script before the second review's fixes, for what the objects hold). The tools found were Visual Studio's own, LLVM 19.1.5. `Release` renames four functions, §26's: the two `_Getvals`, the vector constructor iterator and `vfloat_impl<8>`'s constructor. `Debug` renames 43, among them `sqrt(float)`, `abs(float)`, the C library's inline `fabsf` and `wmemcpy`, and `csk::time_kernel`: Dawson's case, each a function any other object of a program may define. What the variant's objects hold, before the renaming: no weak external in either configuration; COMDAT selections "any" (17 in `Release`, 60 in `Debug`), "associative" (8, 132) and one "no duplicates" in `Release`, where `/Gy` gives a function that is not inline a section of its own and the kernel is the object's only one (`Debug` has none); and one `/alternatename` directive, for a datum of the standard library. The `windows` job as committed, `Release` with every target: of 185 tests none fails and two skip, and `PhotonBeams.OwnObjectMatchesBruteForce` passes and is not skipped, so the device picked the renamed object. `Debug`, the library and its beam tests: of 34, the same two skip, 31 pass and one fails, §26's. The library's symbol table lists the renamed copies and both kernels, and a second build of `Release` does nothing (`win4.log`). Earlier forms of the script, the same renames and tests: `win3.log` (a284836), and a first spike with Ninja and `dumpbin` (`win2.log`).
  - **Seen here**, on COFF objects from Clang for the MSVC target with LLVM 23's tools (`coff-local.out`): shared functions renamed and the entry point kept; two objects given one suffixed name, of which LLVM's linker keeps one copy beside the unrenamed one, where it keeps one in all without the renaming; a vtable pointing at shared code refused; an initialiser refused; a weak external that defaults to shared code, or to static code, refused; shared data that reaches shared code by a static label, or points at the object's own static code, refused; private data pointing at shared code, and shared data without code, accepted; an object with nothing shared copied; a file that is no object refused; and a reader that prints the selection, a relocation, a symbol's section or the COMDAT flag otherwise refused.
  - **Untried**: a DLL build, Ninja with this form of the script, `RelWithDebInfo`, `/Z7`, a host that compiles with `/GL`, a unity build of more than one source (the variant's target turns unity builds off, since each object is renamed by itself), Windows on Arm (the branch is for x64 compilers alone), and LLVM tools other than 19.1.5 and 23.1.4.
  - **Not timed.** No Windows machine is at hand, and MSVC compiles this kernel, not GCC or Clang: §25's ratios are not Windows's, and the gain there is unmeasured.
  - **What the user decides with this branch.** LLVM implements the renaming for COFF (`llvm/lib/ObjCopy/COFF/COFFObjcopy.cpp`), and its use to keep COMDATs apart would be this library's own: the method is §25's, proven on ELF in mr-sanders, and new on COFF. A host without LLVM's tools is where it was.
  - **CI.** The `windows` job's Visual Studio has the tools, so it builds the variant and its tests run on the renamed object; a step fails the job if that object is not there (`win5.log` is that job).
- **§26's Windows `Debug` failure is in three of four `Debug` runs**: `Beams.CommitIsALibraryTask` failed with a second object at the library's own flags, not renamed (`win1.log`), and with the renamed AVX2 object (`win4.log`, `win5.log`), and passed once with it (`win3.log`). The test builds a map and calls no gather, and the variant holds the gather's kernel alone, so it is not the variant's; no `Debug` run with the option off is on record. Open.

## 28. Revision 18 changes

M6 on the GPU, after the user's steer of 2026-12-08 that M6 optimizes the GPU paths as it did the CPU's. First a profile of the two GPU hosts, to see where the library's time is; then the first item, on a branch of its own, `m6-gpu-cull`, on `m6-bm3-windows`. Records in `out/m6/gpu/` (`profile/`, `cull-review.md`, `cull-review-2.md`) and `out/m7/GN7/`, outside the repository.

- **Where a GPU render's time in the library is** (`out/m6/gpu/profile/`; one run each, untimed). mr-sanders, volumetric-caustic at 320x240 on an RTX 4070 Laptop: the photon map's builds are 679 ms of a 4.15 s render and their `radius` phase, the Knn search of §23, 586 ms of that, on the CPU though the render is the GPU's. The pbrt-v4 fork's `--gpu` SPPM, cornell-glossy at 512² and 64 iterations on an RTX 3090: the photon-storing style renders in 2.9 s of which pbrt's kernels are 1.31 s, so more than half is the host's side of each iteration (the deposits' download, the CPU build, the upload), over 12.3 M photons that no cull thins; the classic style's kernels are 1.99 s, 1.43 s of it the photon pass's material kernels, the credit's BSDF evaluation and not the kd walk.
- **The cull mask on the GPU** (§11's M6 item; §5). `csk::gpu::CullMask` (`cskNewGpuCullMask(gpu, radius)`, `cskRetainGpuCullMask`, `cskReleaseGpuCullMask`, `cskGpuCullMaskClear`, `cskGpuCullMaskGetData`) holds `csk::CullMask`'s 2^22 bits, 512 KiB against the GPU device's budget, in device memory. Its `view()` is the CPU mask's `CullMaskView`, whose `mark` and `keeps` were `CSK_HD` since M1b and mark with an atomic OR in device code, so a host that finds its lookup points and stores its photons in device code culls there as a CPU host does, and both keep the same photons. Until now the bits were host memory only, and such a host stored every photon.
  - **The form** is the CPU mask's, with nothing new: Kern23's own passes mark and test in their shaders [Kern23 §3.7], and the FG+ repository's a byte a cell with plain stores (§22). Creation zeroes the bits and waits for the stream, as `cskNewGpuDeposits`; `cskGpuCullMaskClear` queues a `cudaMemsetAsync` on the device's stream and returns, so it orders with the host's launches there, and a host that marks on another stream orders it itself (`docs/conventions.md`, `docs/sppm.md`). A build without the GPU runtime has the entry points, which fail as its others.
  - **Tests.** A kernel's marks leave the CPU mask's bits word for word and its `keeps` are the CPU's, on every CUDA device, over points of either sign and beyond the grid's clamp, through an allocator that hands out memory with every bit set (`GpuCullMask.MarksAndKeepsAsTheCpuMask`); the memory held, the refusals and a host's pending CUDA error (`HoldsItsBitsAndRefuses`, `LeavesAnErrorNotItsOwn`); the sticky-fault test releases one; `Device.GpuNeedsTheGpuRuntime` and the C consumer cover the build without the runtime.
  - **What it buys a host.** The pbrt-v4 fork's `--gpu` SPPM, which stored every photon hit (1.29 to 2.67 times `--wavefront`'s on its five scenes), makes one and gives its view to the kernels that took the host mask's on `--wavefront`: 18 lines of its `sppm.cpp`, no kernel's code changed (the fork's local branch `m7-gn7`). Gates declared before the binary existed (`out/m7/GN7/declared.md`), all met, here as run on this branch's own tree after the fork's review (`out/m7/GN7/final/`): the photon-storing style within 6.4e-7 of the pixel on every pixel of the five scenes against the build before it; photons stored 0.998 to 1.000 of `--wavefront`'s; `--wavefront` bit for bit. Whole runs of 64 iterations on an RTX 3090, four a side in the order A B B A A B B A: caustic-prism at 512² 0.773 of the time (11.62 s against 15.04 s), caustic-glass 0.957 and cornell-glossy 0.945, each mean below the other build's range; cornell-glossy at 128², Kern23's case against a cull (few photons culled, their Table 4), 1.003, within it; cornell-glossy at 512² on an RTX 4070 Laptop 0.963. (Revision 18 gave a first binary's figures, on 38e4198 with the mask alone: 0.774, 0.962, 0.944, 0.987 at 128² and 0.965, and 15 lines; corrected in revision 20.) The gain is the host's side of each iteration, which fewer photons shorten: their download, the CPU build and the upload.
- **Read or measured, and not taken** (`out/m6/gpu/`):
  - Pinned host memory for the transfers: from 10 MB up a pageable copy takes at most 11 % longer than a pinned one on both cards (under 0.1 ms more at 1 MB; `profile/xfer.txt`), and pinning the buffer (`cudaMallocHost`, 2.4 ms at 10 MB, 25 ms at 127 MB) costs more than one pass's transfers save.
  - The pick accumulated in the intersection program in place of an any-hit call: OptiX promises one call a primitive for the any-hit program alone (`OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL`), not for the intersection program.

## 29. Revision 19 changes

M6's second item on the GPU, on a branch of its own, `m6-gpu-knn`, on `m6-gpu-cull`. Records in `out/m6/gpu/GQ1/` (`declared.md`, `result.md`, `analysis-4070.txt`, `analysis-3090.txt`, `bench-analysis.txt`, `review-1.md`), outside the repository.

- **The Knn radii on a GPU device** (§11's M6 item; §28's profile: the stage was the library's largest phase on a GPU render, and ran on the CPU). `cskPhotonMapBuildWith(map, pass, radius, gpu)`, in C++ `map.build(pass, radius, gpu)`, is `cskPhotonMapBuild` whose Knn stage a kernel on the GPU device runs over the tree the CPU has just built.
  - **The form** is no new method: the stage is §23's own search (Jensen's heap search over the kd tree [Jen01c §2.3.4], GK2's form), one function for the CPU and the kernel (`src/knn.h`), moved to the device as the kd walk's lookups are (§5, §6). Both sides are compiled without contraction of a product and a sum (`-ffp-contract=off`; nvcc's `-fmad=false` for the kernel's file alone), so the map is the CPU build's bit for bit, except where a squared coordinate difference is subnormal, which the CPU's builds flush to zero (`fp_env.h`) and a kernel keeps. Up to 64 neighbours; more, or any other policy, or no GPU device, is the CPU build without a word. The device holds 28 B a deposit for the stage and the map's device 4 B. Outside the budget, the CUDA context keeps the kernel's stack from its first launch, 1584 B for every thread the GPU can run where CUDA's default is 1024 B: 68 MiB more on the RTX 3090 and 30 MiB on the RTX 4070 Laptop (`stack/run-3090.txt`, `run-4070.txt`).
  - **The GPU device only helps.** Whatever fails on it (a refused allocation, its budget, a CUDA error, a pending error of the host's, which is left pending) is a warning on the map's device, and the CPU finds the radii; a CPU device given as `gpu` is refused. A host may therefore pass the device it renders with, unconditionally.
  - **Not taken for it**: the RT-core searches [Evan21, Zhu22], since the cap radius is the scene's and their boxes would overlap (`declared.md`); and `time_widths`, a timed pass's stage, which stays on the CPU.
  - **Measured** (`declared.md`'s rule, written before the binaries; mr-sanders 58e3504 with the one changed call against the same trees without it, A,B,B,A, every image and photon count equal in 84 of 84 runs). RTX 4070 Laptop, six rounds, the render's time with 95 % intervals: volumetric-caustic 0.921 [0.912, 0.929], water-caustic 0.972 [0.970, 0.975], classroom_night 0.888 [0.875, 0.901], caustic-beam-test 0.927 [0.922, 0.932]; the radius phase is 0.12 to 0.22 of the base's. RTX 3090 over Thunderbolt, three rounds: 0.897 [0.881, 0.914] and 0.957 [0.946, 0.968]. On two CPU renders, where only the shared function differs: 1.011 [1.005, 1.016] and 1.010 [0.995, 1.025], inside the 1.000 to 1.024 that two binaries of one code show on this machine; `csk_bench`'s Knn builds, the CPU stage alone, take 0.981 of the base's time over eight rows.
  - **Reviewed** independently, twice (`review-1.md`, `review-2.md`): six defects, all in the failure path, the comments, the documents and the tests, one of them a crash in mr-sanders where its GPU pool had declined a scene; fixed, and the six scenes rendered again to the base's pixels. The second review approved with nits, which are taken. The timed trees are `m6-lib` 38e4198 with and without the change, before those fixes, not this branch's.
  - **Open, for the user**: `cskPhotonMapRunPasses` builds without a GPU device; whether it takes one goes with the entry point's name and shape, which are theirs.
  - **mr-sanders** takes it with one changed call and an accessor (local, never pushed). Its pin moves when the user moves it.
- **What remains of the round trip, and the user's decision.** After this, a GPU render's map build is 2 to 12 % of the four renders above: the CPU still sorts the deposits into the kd tree, and they cross to the host and back. The user, 2026-12-08: photons should never leave the device, before V1; language bindings are a host's own work. One piece serves every case that needs the CPU's map today (Knn and PerQuery radii, timed deposits, the kd walk): the kd order built on the device, after which this revision's kernel, reach and the payload run over it as they do after an upload. The candidate is Wald's construction by one sort a level [Wald22], adapted to §5's layout; `out/m6/gpu/GQ3/declared.md` declares its measurement against the CPU path it would replace. A host changes too: mr-sanders builds one CPU map for its CPU workers and every GPU, and traces a pass on the CPU where the scene has a medium, volume caustics, ambient occlusion, a splat cloud or a caustic light without a closed form.

## 30. Revision 20 changes

§29's last item, built: the photon map's kd order on the device, so that a pass's deposits made there need not leave it. On a branch of its own, `m6-gpu-kd`, on `m6-gpu-knn`. Records in `out/m6/gpu/GQ3/` (`declared.md`, `result.md`, `lib/`), `out/m6/gpu/kd2/` (measurements), `out/m6/gpu/kd-final3/` (tests), `out/m6/gpu/kd-review/` and `out/m7/GN9/`, outside the repository.

- **The kd order built on the device** (§6; §11's M6 item). `cskGpuPhotonMapBuild` and `cskGpuPhotonMapBuildDeposits`, in C++ `gpu::PhotonMap::build`, put the deposits in kd order where the map needs one: under `CSK_GPU_ACCEL_NONE`, the kd walk's map, with any policy, and for Knn radii under an IAS or GAS. No entry point is new. Until now they took Global and Deposited radii alone and kept the arrays' order, so a host that wanted Knn or PerQuery radii, or the kd walk, downloaded its deposits, built the CPU map and uploaded it.
  - **The form** is Wald's construction by one sort a level, by tag then coordinate [Wald22 §3.1], adapted to §5's layout: his trees are left-balanced, where §5's trees split a range at its middle along its widest axis and leave `kLeaf` or fewer unsplit, so a deposit's range follows from its index alone. A level is one CUB radix sort of (key, index) pairs, tag and coordinate in one 64-bit key as his §7.1 suggests (his code does not). The key's upper half is the range's first index, where his is the node's tag, and its lower half the coordinate's bits, in their order, along the widest axis of the range's tight bounds: the CPU build's rule, the bounds found by atomics a level at a time. A deposit already at a median, or in a leaf, sorts by its own index and stays. Then the records are gathered once, §29's kernel finds Knn's radii over the tree, and under NONE reach is taken bottom-up, a depth a launch; under an IAS or GAS nothing reads it, so a Knn map there has none, as a Global one. The CPU and device builds share the function that numbers a depth's ranges (`photon.h`'s `level_range`).
  - **What the map is.** `cskPhotonMapBuild`'s over the same deposits, but for the order within a leaf, the side of deposits equal along a split's axis, and where coordinates or extents are subnormal, which the CPU build flushes to 0 (`src/fp_env.h`): its rule's tree (each range's median at its middle along the range's widest axis, reach over each subtree, the map's box), and each deposit's radius the CPU build's, Knn's bit for bit under §29's terms. `GpuKdOrder.IsTheCpuBuildsOnTheDevice` checks that against the CPU build on every CUDA device, over Global, Deposited, PerQuery and two Knn settings, from no deposit to 200,000, with trees whose leaves lie at one depth and at two, apart, on a lattice (ties within ranges) and all at one point. A walk finds the same photons in another order, so a sum over them may differ in its last bits (`docs/conventions.md`).
  - **Refused**, the map left empty: timed deposits, whose Knn stage is `time_widths`, and Knn radii of more than 64 neighbours (`CSK_ERROR_UNSUPPORTED`: the CPU map has both); PerQuery radii under an IAS or GAS, as the upload refuses them; more deposits than `INT_MAX`, CUB's count, for a kd order (`CSK_ERROR_CAPACITY`).
  - **Memory.** Until the build returns it holds, against the device's budget and besides the map, a copy of the deposits' nodes (24 B a deposit), under an IAS or GAS their kd order too (24 B), and the order's scratch: about 31 B a deposit (a level's sort, its keys and indices double-buffered, every level's bounds, the axis; padding makes it 112 B at one deposit) and CUB's own, which CUB does not document: 80 KiB at the tests' largest sort.
  - **The store keeps its arrays** (the user's decision of 2026-12-08, the review's question 13: the speed for a little memory). `cskGpuPhotonMapBuildDeposits` copies the store's nodes as `cskGpuPhotonMapBuild` copies arrays, reads its records where they are, and on success empties it, its memory kept for the next Compact. It took them before (critic G17), so every Compact after a build allocated the store afresh, while under NONE and for Knn the map freed them after the sort. A refused or failed build now leaves the store as it was. That closes §20's open item on swapping a taken store's arrays back.
  - **`CSKGpuPhotonMapData.kd` is gone** (the review's question 14, the user's decision of 2026-12-08): every NONE map is in kd order, uploaded or built, and under an IAS or GAS nothing reads the order. The struct's layout changes, so the version that ships M6 says so. The sort under NONE stays (question 12): that map is the kd walk's.
  - **A readback waits for its stream.** A first commit, a defect the change showed and not its own: the library read small results back from the device (OptiX's compacted size and a build's refused-deposit flag) with `cudaMemcpyAsync` into pageable memory and read them on return, which CUDA's documentation does not promise ("might be synchronous with respect to host", API synchronization behavior). One function, `detail::read_back`, copies and waits; every single-value read goes through it. The other direction had one such copy, an IAS's instance from a local variable, which a refused allocation could unwind past; it now waits at once. And a failed call waits for the stream before it returns (`detail::drain`), as one that succeeds does, so no queued work still reads the caller's memory: an upload's copies from the CPU map's or the CPU guide's pageable arrays, and a device build's reads of the caller's arrays (the second review's nit 8, the third's finding 1 and nit 5). No test failed before any of them.
  - **Measured.** The prototype, against a rule declared before it ran (`GQ3/declared.md`: no slower than a plain copy to the host, the CPU build and the upload, at 1,000,000 and 4,000,000 deposits, both cards, uniform and clustered points, every check passing): met by the plain form; finishing small ranges serially did not pay and is not taken (`GQ3/result.md`). Then the library's own build against the path it replaces, a download, `cskPhotonMapBuildWith` with the GPU device and an upload (`GQ3/lib/`'s harness on the third commit before it was committed, `out/m6/gpu/kd2/gq3/`, median of 5, ms):

    | card | deposits | PerQuery, NONE | of the round trip | Knn 16, IAS | of the round trip |
    |---|---|---|---|---|---|
    | RTX 3090 (eGPU) | 100,000 | 2.9 | 0.20 | 4.5 | 0.25 |
    | RTX 3090 (eGPU) | 1,000,000 | 14.5 | 0.12 | 31.1 | 0.19 |
    | RTX 3090 (eGPU) | 4,000,000 | 57.9 | 0.11 | 123.0 | 0.18 |
    | RTX 4070 Laptop | 100,000 | 3.9 | 0.50 | 6.7 | 0.57 |
    | RTX 4070 Laptop | 1,000,000 | 19.8 | 0.34 | 39.9 | 0.45 |
    | RTX 4070 Laptop | 4,000,000 | 192.5 | 0.66 | 262.8 | 0.61 |

    Uniform points; clustered ones 0.11 to 0.22 on the 3090 and up to 0.73 on the 4070. The 3090 is on Thunderbolt, which lengthens the transfers the build removes (its round trip at 4,000,000 takes 513-699 ms, the 4070's 286-429 ms). The 4070's build grows faster than its deposits from about 750,000 (`out/m6/gpu/kd2/sizes/`): its time a million is 19.2 ms at 750,000, 21.6 at 1,000,000, 25.9 at 1,250,000 and 39-41 from 3,000,000, 2.8 times the 3090's, which is flat at 14.5 ms. That is consistent with its 32 MiB L2, though no cache was measured: a level's sort holds 24 B a deposit and its bounds and keys kernels gather the 24 B nodes, so a level outgrows it between about 700,000 and 1,400,000 deposits, where the 3090's 6 MiB holds one only below about 250,000. The allocations are not it (3.66 of 171.26 ms at 4,000,000, `GQ3/run-4070.txt`). The sorted levels are the cost there; see Not done.
  - **Tests** (`out/m6/gpu/kd-final3/`): the whole suite on both cards, 328 tests, with the seven opt-in or hardware-bound ones skipped as before; the sticky fault; the build without the GPU runtime, 206 tests; compute-sanitizer's memcheck with its leak check and initcheck on `GpuKdOrder.*`, and memcheck on the device-build, store and refusal tests and the GPU guide's two refusal tests, nine, no error; each earlier commit alone, built and its GPU and photon map tests passed. Added after the review: trees whose leaves lie at two depths (18, 37 and 150,000 deposits), deposits on a lattice, the device's peak over arrays and over a store, the INT_MAX refusal, records of 0, 6 and 8 B read from an odd address under NONE, and Knn maps built on the device traced through OptiX against the CPU build's and run to run.
  - **Reviewed** independently (`out/m6/gpu/kd-review/`), three rounds. The first (`review-1.md`, of the first two commits as they were) approved with nits and put three questions to the user (12-14, answered above). The second (`review-2.md`, of all four) found each finding fixed or reasonably narrowed and no defect in the code; its two should-fix items were text (the memory sentence, now per array, and the 4070's L2, now stated as consistent with the record, not measured), and its nits were taken but the last (Not done), among them the waits in failure paths and the INT_MAX refusal checked by its message. The third (`review-3.md`, a check of those fixes) found them right and complete; its one should-fix item was text (the reason given for the waits), its nits the 4070's text and GN9's, the messages' wraps, and the GPU guide's upload, which had nit 8's pattern and now waits too.
  - **Not done.** `time_widths` on the device, so a timed pass's Knn map still crosses to the host. Less traffic for the sorted levels (each level's bounds, keys and sort), 82 to 93 % of the prototype's time and, on the 4070 above, likely bound by memory: a narrower key on the upper levels (a level's ranges numbered in level + 1 bits, where the first index takes the count's), or one sort per axis before the first level and a stable split of the three sorted lists at each, the textbook O(n log n) build [de Berg et al., *Computational Geometry*, 3rd ed., §5.2], which reads and writes a few words a deposit a level where a radix sort of 64-bit keys passes over them up to seven times. Neither is measured. A build over the map's own arrays in place. No copy of the nodes in a kd build (the second review's nit 9): the order reads positions alone, so the gather into kd order could set the radii and raise the refused flag, read back with the box, for 24 B a deposit less, a pass and a host wait; unmeasured.
- **What changes for a host.** One call where there were three: `gmap.build(deposits, radius)` for `deposits.download(pass)`, `map.build(pass, radius, gpu)` and `gmap.upload(map)`, and no CPU map of that pass exists. So a host that also reads the pass on the CPU (mr-sanders' CPU workers, and its render on the CPU after a device is lost) keeps the round trip for those renders, or downloads when it needs to.
  - **The pbrt-v4 fork's `--gpu` SPPM** (local branch `m7-gn9`; `out/m7/GN9/result.md`), rebuilt on the third commit with the third review's fixes (682cdb9, `final2/`) and every declared gate run again on it, as declared: all pass, the fork's own review still to come (the estimate against the old build at 16 iterations on five scenes, within 6.4e-7 or bit for bit; an iteration gathered in parts within 4.93e-7; the counts of paths, stored photons and visible points; `--wavefront` bit for bit). Whole runs on the 3090 take 0.725 to 0.982 of the old build's time, each below its range (`photons`: cornell-glossy at 512² 0.725, caustic-prism 0.882, caustic-glass 0.966, cornell-glossy at 128² 0.982, flush-128 0.818; `visiblepoints` 0.792 and 0.824), and on the 4070 0.883 and 0.935. The device's peak for `photons` is 1937-1947 MiB against 1847, the store holding `maxdepth` times the slots, as the user accepted on 2026-12-08; `visiblepoints`' is unchanged, 1831 MiB. At twice the slots (on the second commit as first written, 71061ca, `store/`) it was 1859 MiB, and flush-128 then took 0.933.
  - **mr-sanders** takes it next, on its local branch `csk-gpu-photons`: a lone GPU keeps its photons, the map built where they are (GQ4, `out/m6/gpu/GQ4/`, on the third commit as first written, 10a11d6). On gclass, the one of its four GPU scenes whose photons the device traces, the render takes 0.875 of its time before on the 4070 and 0.611 on the 3090, its images equal, and the card's peak is 2967 to 3015 MiB against 2717 on the 3090; the other three, whose photons the host traces, are bit for bit on the 4070.
- **Open, for the user.** Whether `cskPhotonMapRunPasses` has a device counterpart: it sizes a `photons` pass's parts by the CPU device's memory and builds each on the CPU, and a host on the device does that split itself, as the fork does. The library's version for §28 to §30's additions, which the fork's `find_package` should then ask for. Four patents around kd-tree construction on GPUs were seen while reading for the build and are noted only (US 10,297,073, US 9,396,512, US 8,581,914, US 8,928,658): their claims are not read against it here, and nothing is concluded.
