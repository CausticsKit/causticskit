# Metropolis photon tracing on the library

Hachisuka and Jensen [HJ11] trace photon paths by a Markov chain over their random numbers
[KSA02 2], whose target is the path's visibility, within SPPM. The library gives the walk's
warps and the lookups that decide visibility; the chain is the host's.

1. **The state** is the host's vector of uniforms, which its walk reads in place of a
   generator [HJ11 6]. The library draws none: `csk::guide::sample(g, path, u_point, u_dir)`
   takes four, `csk::guide::aim` and `aim_infinite` none, and the host tests
   `csk::roulette_survival`'s probability with its own. A `Pairs` table changes at each
   `Guide::update`, and with it the path a state names; `Power`'s does not.
2. **Guide credits.** The chain's photons are not the guide's draws, so only the uniform paths
   may credit a `Pairs` guide's feedback: the chain's would skew `Guide::update` (derived).
3. **V** is 1 if any photon of the path reaches a measurement point [HJ11 3.2]. In
   [sppm.md](sppm.md)'s classic style the visible points form a `PhotonMap` built with
   `csk::Radius::deposited()`, and V is whether
   `csk::gather(view, csk::Query{x}, csk::Kernel::Uniform, visit)` visits anything at any
   deposit x; the visits are the splat. On a GPU, the deposits are stored at radius 0 with
   their chain in `Deposit::host_bits` or the record, and
   `PhotonMap::find_pairs(csk::GpuQueries(store.arrays()), pairs, use)` names the visible
   chains through `csk::records(store.arrays())`. `CullMaskView::keeps` is conservative
   (cull.h): it can rule a path out, never in.
4. **A step** [HJ11 Fig. 3]: a visible uniform path replaces the current one, HJ11's replica
   exchange [HJ11 4.2]; otherwise the current path mutates by HJ11's eq. 9, and the candidate
   is accepted if it is visible. The current path then splats. The mutation size adapts
   toward 23.4 % acceptance [HJ11 5.2].
5. **Reweighting.** Splatted photons carry a uniform photon's flux, P / n with n the steps,
   and the image is scaled by V_c, the visible share of the uniform paths [HJ11 4.3].
6. **The chain is the host's**: its state, lazy coordinates and mutations [KSA02 4], and its
   counts. On a GPU, V comes per `find_pairs` batch, so chains step a wave at a time.

The check: against uniform photon tracing at equal time [HJ11 7].
