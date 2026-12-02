// The CPU photon map: mr-sanders' kd build over the split layout (Q17), radii by policy,
// time widths and reach.
#pragma once

#include <opencaustics/photon.h>

#include <cstdint>

#include "object.h"
#include "pass.h"

OC_API_NAMESPACE_BEGIN

struct OCPhotonMapImpl : oc::detail::Object {
    explicit OCPhotonMapImpl(OCDeviceImpl* d) : Object(d), nodes_(d), records_(d), times_(d) {}

    // Takes the pass's deposits; on any failure the map is left empty and the failure
    // thrown. Bumps the generation either way. A build adds to the device's stats
    // "photon_map.build_seconds" and "photon_map.deposits".
    void build(OCPassImpl& pass, OCRadiusDesc const& radius);
    OCPhotonMapData data() const;
    // The core's gather over the nodes, for ocPhotonMapGather.
    void gather(OCQuery const& q, OCKernel k, OCGatherFunction visit, void* user) const;

  private:
    void clear() noexcept;

    oc::detail::Buffer<oc::PhotonNode> nodes_;
    oc::detail::Buffer<uint8_t> records_;
    oc::detail::Buffer<oc::PhotonTime> times_;
    uint32_t record_bytes_ = 0;
    uint32_t generation_ = 0;
};

OC_API_NAMESPACE_END
