// The kd walk on the device (plan-m3 GL10, PLAN.md Q19): query i's oc::pick and oc::gather over
// a PhotonMapView, run alike by the host, by a plain CUDA kernel (kd_walk_kernel.cu) and in an
// OptiX raygen (kd_walk.cu).
#pragma once

#include <opencaustics/records.h>

#include <cstddef>
#include <cstdint>

// A gather's visitor, the kd walk's and the link test's (programs.h).
struct LinkVisit {
    uint32_t* set; // a bit per photon
    oc::FixedSum<1> sum;
    OC_HD void operator()(uint32_t i, float w) {
        set[i / 32] |= 1u << i % 32;
        sum.add(0, w);
    }
};

struct Walks {
    oc::PhotonMapView<oc::RgbPhoton> map;
    oc::Luminance lum; // FluxLuminance's
    oc::Query const* queries;
    oc::Picked* picked;
    uint32_t* sets; // `words` a query: a bit per photon gathered
    uint64_t* sums; // the FixedSum<1> of its gather's weights
    uint32_t words;

    OC_HD void operator()(uint32_t i) const {
        oc::Query const q = queries[i];
        picked[i] = oc::pick(map, q, oc::Kernel::Cone, oc::FluxLuminance<oc::RgbPhoton>{map, lum});
        LinkVisit visit{sets + std::size_t{i} * words, {}};
        oc::gather(map, q, oc::Kernel::Cone, visit);
        sums[i] = visit.sum.fx[0];
    }
};

// Queues w(i) for i < n, one a thread, on `stream` (a cudaStream_t).
void queue_walks(Walks const& w, uint32_t n, void* stream);
