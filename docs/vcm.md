# VCM on the library

Vertex connection and merging [GKD12; GeoTR] merges each eye vertex with nearby light subpath
vertices. The library holds those vertices as a `PhotonMap` an iteration and finds the merges;
subpaths, connections and every weight stay the host's (`csk::mis` is CK20's, unused here).

1. **Deposits.** Each light vertex y_i, i ≥ 1, with a non-delta lobe [GeoTR 2.3, 5.4], pushed
   as tier 1 pushes photons; unlike [path-tracer.md](path-tracer.md)'s, it need not follow a
   caster.
2. **The record** is the host's type R (trivially copyable, at most 8 B aligned on a GPU): the
   arriving direction, the throughput as a flux (conventions.md's P / n, n being the
   iteration's light subpaths, GeoTR's n_VM), and d^VCM, c^VC and c^VM, which leave η_VCM to
   the merge [GeoTR 6.1]. No BSDF. A path-length cap goes in `Deposit::host_bits` and
   `gather`'s `accept`.
3. **The radius.** Every technique of a path takes the same r [GeoTR 6.1], so not
   `Radius::knn()`. `csk::Radius::global(r_i, 1.0f, 0)` stores the host's r_i (alpha = 1 keeps
   r0), so any schedule, GKD12's r_i = r_1 √(i^(α−1)) [GKD12 6] included, keeps a structure
   for every lookup. `Radius::global(r1, alpha, pass)` is radius.h's Knaus-Zwicker recurrence,
   a few per cent larger (derived); `Radius::per_query()` takes each eye subpath's `Query::r`.
4. **The merge.** At an eye vertex with a non-delta lobe,
   `csk::gather(view, csk::Query{x, 0.0f, r}, csk::Kernel::Uniform, visit)`, r being the radius
   η_VCM holds, calls `visit(i, w)` with w = 1 / (π r²), p_VM's disc [GeoTR eq. 10], and the
   flux carries 1 / n_VM. The merge adds β · f · flux · w · w_VM, f the eye BSDF at
   `view[i].dir` without its cosine, and w_VM from both vertices' quantities, the eye BSDF
   giving both reverse pdfs [GeoTR 4.2-4.3].
5. **The host's**: both subpaths and their quantities, light tracing, connections and their
   weights, the special cases [GeoTR 5], and every random number: the library draws none.
6. **Single stage.** In GeoTR 6.2's variant, which merges with the last iteration's map, both
   subpaths keep c's and an eye path's connections, and light tracing [GeoTR eq. 46], take its
   merges' η_VCM; d^VC and d^VM would mix two radii, and the weights would not sum to 1
   (derived).
7. **On the GPU**, device code stores the vertices with `PhotonSlots<R>::store` in a GPU
   `PhotonDeposits<R>` and builds there ([tier5-extras.md](tier5-extras.md)). Merges run as
   `csk::gather` over a NONE map's `view<R>()`; as `csk::optix::gather` on RT cores, over a
   `Global` map at r_i or clipped to it by `Query::r`, summing in `FixedSum`; or in batches by
   `PhotonMap::find_pairs`, weighed with `records<R>()` as [sppm.md](sppm.md)'s classic credit.

The check: η_VCM = 0 gives BPT's weights [GeoTR 5.5].
