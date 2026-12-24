// The BVH of a beam map, built by Embree's builder [Emb rtcBuildBVH]. As in Embree's BVH8 (Wald et
// al. 2014), a node holds eight boxes and a leaf up to eight beams side by side, so a gather tests
// several at once.
#pragma once

#include <causticskit/beam.h>
#include <causticskit/causticskit.h>
#include <causticskit/photon.h>

#include <cstdint>

CSK_NAMESPACE_BEGIN
namespace detail {

inline constexpr int kBeamWide = 8;
inline constexpr unsigned kBeamDepth = 32; // the builder's default; bounds a gather's stack

// A child is a BeamNode, or a BeamLeaf with the low bit set. An empty slot is 0, its box inverted.
struct alignas(32) BeamNode {
    float lo[3][kBeamWide], hi[3][kBeamWide];
    uintptr_t child[kBeamWide];
};

// n pieces (beam_cut.h), one per lane, with the fields of their beams; dir and len are computed
// as in beam::hit. A lane past n holds a beam of length 0, which beam::hit rejects.
struct alignas(32) BeamLeaf {
    float p0[3][kBeamWide], dir[3][kBeamWide], len[kBeamWide], radius[kBeamWide],
        cone_slope[kBeamWide], s0[kBeamWide], s1[kBeamWide];
    uint32_t index[kBeamWide];
    uint32_t n;
};

// Calls visit for every beam under root that beam::hit accepts for the ray q and footprint f
// within one of the beam's pieces, with the values of that Hit. A beam with a time is weighted
// by its time kernel and skipped at weight 0. Beams are visited in tree order, not map order.
using GatherBeams = void(uintptr_t root, beam::PixelFootprint const& f, beam::Query const& q,
                         PhotonTime const* times, CSKBeamVisitFunction visit, void* user);
// The same for a point: every beam whose kernel contains q.x (beam::hit with a PointHit).
using GatherPointBeams = void(uintptr_t root, beam::PixelFootprint const& f, Query const& q,
                              PhotonTime const* times, CSKBeamPointVisitFunction visit, void* user);
GatherBeams gather_beams;
GatherPointBeams gather_point_beams;
#if CSK_ISA_V3
namespace v3 {
GatherBeams gather_beams; // compiled for x86-64-v3 (isa.h): eight lanes per test
GatherPointBeams gather_point_beams;
} // namespace v3
#endif

} // namespace detail
CSK_NAMESPACE_END
