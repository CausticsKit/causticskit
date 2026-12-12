// The launch params of the library's OptiX modules, filled by gpu_pairs.cpp: a photon map's find or
// a beam map's (optix_pairs.cu), and a photon map's pick (optix_picks.cu); the pick's and the beam
// find's NONE routes share them.
#pragma once

#include <causticskit/guide.h>

#include "gpu_kernels.h"

CSK_NAMESPACE_BEGIN
namespace detail {

// An IAS or GAS map's photons (optix::Photon) for csk::optix's programs, as optix::Photons but for
// records of any size, [i] a record's first byte. No member initializers: CUDA allows a
// __constant__ variable no constructor that does anything.
struct NodeMap {
    unsigned char const* photons;
    PhotonTime const* times;
    uint64_t handle; // the map's GAS
    uint32_t n, pitch, node_offset;

    CSK_HD PhotonNode const& node(uint32_t i) const {
        return *reinterpret_cast<PhotonNode const*>(photons + std::size_t{i} * pitch + node_offset);
    }
    CSK_HD unsigned char const* operator[](uint32_t i) const {
        return photons + std::size_t{i} * pitch;
    }
};

// A beam map's pieces and its windows (cskBeamMapFindPairs), plain fields as NodeMap's.
struct BeamFind {
    beam::GpuPiece const* pieces;
    PhotonTime const* times;
    unsigned char const* queries; // CSKBeamQuery, stride apart
    uint64_t handle;              // the map's GAS
    float eye[3], angle;          // its PixelFootprint
    uint32_t stride;

    // Query i, a CSKBeamQuery's eleven floats (gpu_pairs.cpp checks the layout).
    CSK_HD beam::Query query(uint32_t i) const {
        float const* const f = reinterpret_cast<float const*>(queries + std::size_t{i} * stride);
        return {{f[0], f[1], f[2]}, {f[3], f[4], f[5]}, f[6], f[7], f[8], f[9], f[10]};
    }
    // Whether q's window meets piece p's beam there with a time kernel > 0, as cskBeamMapGather
    // visits it.
    CSK_HD bool hit(uint32_t p, beam::Query const& q, beam::Hit& h) const {
        beam::GpuPiece const& g = pieces[p];
        return beam::hit(g.header, q, h, {{eye[0], eye[1], eye[2]}, angle}, &g.piece) &&
               time_kernel(times ? times + g.piece.beam : nullptr, q.time) > 0.0f;
    }
};

// Queues on `stream` the pairs of queries [first, first + n), n > 0, over a NONE beam map's tree
// of its pieces in kd order (kd_piece_boxes). A cudaError_t.
int find_beam_pairs_kd(BeamFind const& b, Bounds3f const* tree, uint32_t n_pieces, uint32_t first,
                       uint32_t n, PairSink const& sink, void* stream) noexcept;

struct PairParams {
    NodeMap map;
    QueryArrays queries;
    BeamFind beams;
    PairSink sink;
    uint32_t first;       // the batch's first query, at launch index 0 or primitive 0
    uint64_t queries_gas; // a PerQuery map's find: the batch's query balls
};

// A deposit's energy (CSKRecordEnergy) from its record's first byte.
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

// A pick's arrays beside its queries (CSKGpuPickDesc), strided, and the Surface feedback it
// credits.
struct PickArrays {
    unsigned char const* u;
    unsigned char const* credit; // null, or no feedback: no credits
    unsigned char* index;
    unsigned char* scale;
    uint32_t const* count; // null: every query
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
    // A deposit's credit, w times its query's, to the cell its record names.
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
    NodeMap map;
    QueryArrays queries;
    PickArrays pick;
    Energy energy;
    Kernel kernel;
    uint32_t first;
};

// Stores the params, PairParams or PickParams, where a launch reads them, in a kernel queued on
// `stream`. A cudaError_t.
template <class P> int store_params(P* to, P const& p, void* stream) noexcept;

// Queues on `stream` the picks of queries [first, first + n), n > 0, over a NONE map's kd walk
// (csk::pick) of records `record_bytes` apart. A cudaError_t.
int pick_kd(PhotonMapView<unsigned char> const& m, uint32_t record_bytes, QueryArrays const& q,
            PickArrays const& a, Energy const& e, Kernel k, uint32_t first, uint32_t n,
            void* stream) noexcept;

} // namespace detail
CSK_NAMESPACE_END
