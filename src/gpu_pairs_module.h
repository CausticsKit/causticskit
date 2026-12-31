// The launch params of the library's OptiX modules, filled by gpu_pairs.cpp: the finds of a photon
// or beam map (optix_pairs.cu) and the pick of a photon map (optix_picks.cu). The NONE routes of
// the pick and the beam finds use the same structs. As in gpu_kernels.h, a function that takes
// `stream` queues its work on it, and an int result is a cudaError_t.
#pragma once

#include <causticskit/guide.h>

#include "gpu_kernels.h"

CSK_NAMESPACE_BEGIN
namespace detail {

// The photons (optix::Photon) of an IAS or GAS map for the csk::optix programs: as optix::Photons,
// but [i] is the first byte of a record of any size. No member initializers: a __constant__
// variable needs an empty constructor.
struct RawPhotons {
    unsigned char const* photons;
    PhotonTime const* times;
    uint64_t handle; // the map's GAS
    uint32_t n, pitch, header_offset;

    CSK_HD PhotonHeader const& header(uint32_t i) const {
        return *reinterpret_cast<PhotonHeader const*>(photons + std::size_t{i} * pitch +
                                                      header_offset);
    }
    CSK_HD unsigned char const* operator[](uint32_t i) const {
        return photons + std::size_t{i} * pitch;
    }
};

// The pieces of a beam map and the windows of a find (cskBeamMapFindPairs). A point find
// (cskBeamMapFindPointPairs) has its points in PairParams::queries. Plain fields, as RawPhotons.
struct BeamFind {
    beam::GpuPiece const* pieces;
    PhotonTime const* times;
    unsigned char const* queries; // CSKBeamQuery, `stride` bytes apart
    uint64_t handle;              // the map's GAS, or IAS over instances
    float eye[3], angle, width;   // the map's PixelFootprint
    uint32_t stride;
    // For a window find (gpu_pairs.cpp). cap: the most pieces a window tests before it is marked
    // (mark). marked[j]: whether window j of the batch is marked. windows: the pieces of the
    // marked windows (window_write); a piece's `beam` is its query, and [s0, s1) the tc it holds.
    uint32_t cap;
    uint32_t* marked;
    beam::Piece const* windows;

    // Query i, a CSKBeamQuery's eleven floats (gpu_pairs.cpp checks the layout).
    CSK_HD beam::Query query(uint32_t i) const {
        float const* const f = reinterpret_cast<float const*>(queries + std::size_t{i} * stride);
        return {{f[0], f[1], f[2]}, {f[3], f[4], f[5]}, f[6], f[7], f[8], f[9], f[10]};
    }
    CSK_HD beam::PixelFootprint footprint() const {
        return {{eye[0], eye[1], eye[2]}, angle, width};
    }
    // Whether the window of q meets the beam of piece p within the piece, with a time kernel
    // > 0: the test of cskBeamMapGather.
    CSK_HD bool hit(uint32_t p, beam::Query const& q, beam::Hit& h) const {
        beam::GpuPiece const& g = pieces[p];
        return beam::hit(g.header, q, h, footprint(), &g.piece) &&
               time_kernel(times ? times + g.piece.beam : nullptr, q.time) > 0.0f;
    }
    // hit for window piece k: true only for the piece of the window that holds the hit's tc.
    CSK_HD bool hit_window(uint32_t p, uint32_t k, beam::Hit& h) const {
        beam::Piece const& w = windows[k];
        return hit(p, query(w.beam), h) && h.tc >= w.s0 && h.tc < w.s1;
    }
    // The same for a point (cskBeamMapGatherPoint).
    CSK_HD bool hit(uint32_t p, Query const& q, beam::PointHit& h) const {
        beam::GpuPiece const& g = pieces[p];
        return beam::hit(g.header, q, h, footprint(), &g.piece) &&
               time_kernel(times ? times + g.piece.beam : nullptr, q.time) > 0.0f;
    }
};

// sink.count of a window find has four words: the pairs, the marked windows, and the stretch
// [~count[2], count[3]) of the pairs that holds every pair of a marked window. `from` is the pair
// count before the window's search (counted); a stale, lower one only widens the stretch.
#if defined(__CUDACC__)
__device__ inline unsigned long long counted(PairSink const& sink) {
    return *static_cast<unsigned long long const volatile*>(sink.count);
}
__device__ inline void mark(BeamFind const& b, PairSink const& sink, uint32_t j,
                            unsigned long long from) {
    b.marked[j] = 1;
    atomicAdd(sink.count + 1, 1ull);
    atomicMax(sink.count + 2, ~from);
    atomicMax(sink.count + 3, atomicAdd(sink.count, 0ull));
}
#endif

// What window_beam clips and cuts the windows of a window find by: the box (as box_words) that
// holds the bounds of every beam, and the bits of the largest width of a beam.
struct BeamReach {
    uint32_t box[6], width;
};
// find_beam_pairs_walk: the pairs of queries [first, first + n), n > 0, over the tree of a NONE
//   map's pieces. Marks the windows that pass b.cap.
// beam_reach: adds the reach of n > 0 beams to r, which starts empty (empty_box, width 0).
// window_count: counts[j] = the pieces of window first + j if b.marked marks it, else 0.
// window_write: those pieces and their boxes, from each window's offset.
// find_window_pairs_walk: the pairs of the map's n pieces (in `order` if not null) with the
//   window pieces under `tree`.
// drop_marked: CUB's select removes in place the pairs of marked windows from `count` <=
//   INT_MAX pairs of queries from `first`, and writes the number left to `kept`. Scratch null:
//   only sets `bytes`.
int find_beam_pairs_walk(BeamFind const& b, BoxTree const& tree, uint32_t first, uint32_t n,
                         PairSink const& sink, void* stream) noexcept;
int beam_reach(void const* beams, uint32_t n, beam::PixelFootprint f, BeamReach* r,
               void* stream) noexcept;
int window_count(BeamFind const& b, BeamReach const* r, uint32_t first, uint32_t n,
                 uint64_t* counts, void* stream) noexcept;
int window_write(BeamFind const& b, BeamReach const* r, uint32_t first, uint32_t n,
                 uint64_t const* offsets, beam::Piece* windows, Box* boxes, void* stream) noexcept;
int find_window_pairs_walk(BeamFind const& b, uint32_t const* order, uint32_t n,
                           BoxTree const& tree, PairSink const& sink, void* stream) noexcept;
int drop_marked(void* scratch, std::size_t& bytes, uint32_t const* marked, uint32_t first,
                uint32_t* pairs, uint32_t count, uint64_t* kept, void* stream) noexcept;
// The pairs of points q over the same tree (cskBeamMapFindPointPairs).
int find_beam_point_pairs_walk(BeamFind const& b, QueryArrays const& q, BoxTree const& tree,
                               uint32_t first, uint32_t n, PairSink const& sink,
                               void* stream) noexcept;

struct PairParams {
    RawPhotons map;
    QueryArrays queries;
    BeamFind beams;
    PairSink sink;
    uint32_t first;       // the first query of the batch, at launch index 0 or primitive 0
    uint64_t queries_gas; // PerQuery find: the GAS over the batch's query balls
    RayArrays rays;       // ray find: the segments
};

// The energy of a deposit (CSKRecordEnergy), given a pointer to its record.
struct Energy {
    uint32_t offset, channels;
    float coeffs[4];

    CSK_HD float operator()(unsigned char const* record) const {
        float const* const f = reinterpret_cast<float const*>(record + offset);
        float e = 0.0f;
        for (uint32_t c = 0; c < channels; ++c)
            e += coeffs[c] * f[c];
        return e;
    }
};

// The strided arrays of a pick besides its queries (CSKGpuPickDesc), and the Surface feedback
// that the pick credits.
struct PickArrays {
    unsigned char const* u;
    unsigned char const* credit; // null, or no feedback: no credits
    unsigned char* index;
    unsigned char* scale;
    uint32_t const* count; // null: every query is live
    uint64_t* feedback;
    uint32_t cells, guide_offset, u_stride, credit_stride, index_stride, scale_stride;

    CSK_HD bool sees() const { return credit && feedback; }
    CSK_HD bool live(uint32_t i) const { return !count || i < *count; }
    CSK_HD float u_at(uint32_t i) const { return load(u, u_stride, i); }
    CSK_HD float credit_at(uint32_t i) const { return load(credit, credit_stride, i); }
    CSK_HD void write(uint32_t i, Picked const& p) const {
        *reinterpret_cast<uint32_t*>(index + std::size_t{i} * index_stride) = p.index;
        *reinterpret_cast<float*>(scale + std::size_t{i} * scale_stride) = p.scale;
    }
    // Adds the credit w to the feedback cell that the deposit's record names.
    CSK_HD void see(unsigned char const* record, float w) const {
        guide::credit({feedback, nullptr, cells}, guide::Channel::Surface,
                      *reinterpret_cast<uint32_t const*>(record + guide_offset), w);
    }

  private:
    CSK_HD static float load(unsigned char const* a, uint32_t stride, uint32_t i) {
        return *reinterpret_cast<float const*>(a + std::size_t{i} * stride);
    }
};

struct PickParams {
    RawPhotons map;
    QueryArrays queries;
    PickArrays pick;
    Energy energy;
    Kernel kernel;
    uint32_t first;
};

// Stores the params (PairParams or PickParams) at `to`, where a launch reads them.
template <class P> int store_params(P* to, P const& p, void* stream) noexcept;

// The picks (csk::pick) of queries [first, first + n), n > 0, over the tree of a NONE map whose
// records are `record_bytes` apart.
int pick_walk(PhotonMapView<unsigned char> const& m, uint32_t record_bytes, QueryArrays const& q,
              PickArrays const& a, Energy const& e, Kernel k, uint32_t first, uint32_t n,
              void* stream) noexcept;

} // namespace detail
CSK_NAMESPACE_END
