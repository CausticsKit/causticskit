// The kd walk on the device (plan-m3 GL10, PLAN.md Q19): query i's csk::pick and csk::gather over
// a PhotonMapView, run alike by the host, by a plain CUDA kernel (kd_walk_kernel.cu) and in an
// OptiX raygen (optix_kd_walk.cu).
#pragma once

#include <causticskit/records.h>

#include <cstddef>
#include <cstdint>

// A gather's visitor, the kd walk's and the link test's (optix_params.h).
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
    csk::Luminance lum; // FluxLuminance's
    csk::Query const* queries;
    csk::Picked* picked;
    uint32_t* sets; // `words` a query: a bit per photon gathered
    uint64_t* sums; // the FixedSum<1> of its gather's weights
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

// Queues w(i) for i < n, one a thread, on `stream` (a cudaStream_t).
void queue_walks(Walks const& w, uint32_t n, void* stream);
