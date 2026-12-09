// A beam map's BVH: the tree Embree's builder makes [Emb rtcBuildBVH], in nodes of eight
// boxes and leaves of up to eight beams side by side (Embree's BVH8 and its leaves, Wald et
// al. 2014), so a gather tests several boxes or beams at once.
#pragma once

#include <causticskit/beam.h>
#include <causticskit/causticskit.h>
#include <causticskit/photon.h>

#include <cstdint>

CSK_NAMESPACE_BEGIN
namespace detail {

inline constexpr int kBeamWide = 8;
inline constexpr unsigned kBeamDepth = 32; // the builder's default, and a gather's stack

// A child is a BeamNode, or with its low bit set a BeamLeaf; an empty slot is 0, its box
// inverted.
struct alignas(32) BeamNode {
    float lo[3][kBeamWide], hi[3][kBeamWide];
    uintptr_t child[kBeamWide];
};

// n pieces (beam_cut.h): each one's beam's p0, unit direction, length, radius and cone slope
// (beam::hit's v and blen, in a build's FP mode), its [s0, s1) and the beam's index in the
// map. A lane past n holds a beam of no length, which beam::hit refuses.
struct alignas(32) BeamLeaf {
    float p0[3][kBeamWide], dir[3][kBeamWide], len[kBeamWide], radius[kBeamWide],
        cone_slope[kBeamWide], s0[kBeamWide], s1[kBeamWide];
    uint32_t index[kBeamWide];
    uint32_t n;
};

// Calls visit for every beam under root that beam::hit accepts for q under f within one of
// its pieces, with that Hit's floats; a timed pass's beam is weighed by its time kernel and
// skipped at 0. q is a ray (cskBeamMapGather). The order is the tree's, not the map's.
using GatherBeams = void(uintptr_t root, beam::PixelFootprint const& f, beam::Query const& q,
                         PhotonTime const* times, CSKBeamVisitFunction visit, void* user);
GatherBeams gather_beams;
#if CSK_ISA_V3
namespace v3 {
GatherBeams gather_beams; // compiled for x86-64-v3 (isa.h): eight lanes a test
}
#endif

} // namespace detail
CSK_NAMESPACE_END
