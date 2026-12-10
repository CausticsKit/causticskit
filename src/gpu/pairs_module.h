// The launch params of the library's OptiX module (optix_pairs.cu), filled by pairs.cpp.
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

struct PairParams {
    NodeMap map;
    QueryArrays queries;
    PairSink sink;
    uint32_t first; // the batch's first query, at launch index 0
};

} // namespace detail
CSK_NAMESPACE_END
