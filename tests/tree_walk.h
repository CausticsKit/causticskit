// csk::pick and csk::gather of query i over a PhotonMapView. The same code runs on the CPU, in a
// CUDA kernel (tree_walk_kernel.cu) and in an OptiX raygen program (optix_tree_walk.cu).
#pragma once

#include <causticskit/records.h>

#include <cstddef>
#include <cstdint>

CSK_NAMESPACE_USE

// The gather visitor of the tree walk and of the link test (optix_params.h).
struct LinkVisit {
    uint32_t* set; // a bit per photon
    csk::FixedSum<1> sum;
    CSK_HD void operator()(uint32_t i, float w) {
        set[i / 32] |= 1u << i % 32;
        sum.add(0, w);
    }
};

struct Walks {
    csk::PhotonMapView<csk::RgbPhoton> map;
    csk::Luminance lum; // for FluxLuminance, the pick weight
    csk::Query const* queries;
    csk::Picked* picked;
    uint32_t* sets; // `words` per query: a bit per photon gathered
    uint64_t* sums; // per query: the FixedSum<1> of the gathered weights
    uint32_t words;

    CSK_HD void operator()(uint32_t i) const {
        csk::Query const q = queries[i];
        picked[i] =
            csk::pick(map, q, csk::Kernel::Cone, csk::FluxLuminance<csk::RgbPhoton>{map, lum});
        LinkVisit visit{sets + std::size_t{i} * words, {}};
        csk::gather(map, q, csk::Kernel::Cone, visit);
        sums[i] = visit.sum.fx[0];
    }
};

// Queues w(i) for i < n, one per thread, on `stream` (a cudaStream_t).
void queue_walks(Walks const& w, uint32_t n, void* stream);
