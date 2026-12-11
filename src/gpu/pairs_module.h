// The launch params of the library's OptiX module (optix_pairs.cu), filled by pairs.cpp: a
// photon map's find or a beam map's.
#pragma once

#include "kernels.h"

CSK_NAMESPACE_BEGIN
namespace detail {

// An IAS or GAS map's photons (optix::Photon) for csk::optix's gather programs, as optix::Photons
// but for records of any size, which a find does not read. No member initializers: CUDA allows a
// __constant__ variable no constructor that does anything.
struct NodeMap {
    struct NoRecord {};

    unsigned char const* photons;
    PhotonTime const* times;
    uint64_t handle; // the map's GAS
    uint32_t n, pitch, node_offset;

    CSK_HD PhotonNode const& node(uint32_t i) const {
        return *reinterpret_cast<PhotonNode const*>(photons + std::size_t{i} * pitch + node_offset);
    }
    CSK_HD NoRecord operator[](uint32_t) const { return {}; }
};

// An IAS or GAS beam map's pieces and its windows (cskGpuBeamMapFindPairs), plain fields as
// NodeMap's.
struct BeamFind {
    beam::GpuPiece const* pieces;
    PhotonTime const* times;
    unsigned char const* queries; // CSKBeamQuery, stride apart
    uint64_t handle;              // the map's GAS
    float eye[3], angle;          // its PixelFootprint
    uint32_t stride;

    // Query i, a CSKBeamQuery's eleven floats (pairs.cpp checks the layout).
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

struct PairParams {
    NodeMap map;
    QueryArrays queries;
    BeamFind beams;
    PairSink sink;
    uint32_t first; // the batch's first query, at launch index 0
};

// Stores the params where a launch reads them, in a kernel queued on `stream`. A cudaError_t.
int store_params(PairParams* to, PairParams const& p, void* stream) noexcept;

} // namespace detail
CSK_NAMESPACE_END
