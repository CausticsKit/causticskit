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

    // Empties the map and bumps its generation: what every ocPhotonMapBuild does first, so
    // a refused or failed build leaves it empty.
    void clear() noexcept;
    // Takes the pass's deposits into the cleared map; on any failure the map is left empty
    // and the failure thrown. A build adds to the device's stats "photon_map.deposits",
    // "photon_map.build_seconds" and its phases' seconds (ocDeviceGetStat).
    void build(OCPassImpl& pass, OCRadiusDesc const& radius);
    // ocPhotonMapRunPasses after its argument checks.
    void run(OCPassImpl& pass, OCRadiusDesc const& radius, uint64_t count,
             OCPhotonRangeFunction trace, OCPhotonRangeFunction use, void* user);
    OCPhotonMapData data() const;
    // The deposits' bounding box, lo > hi when empty (ocPhotonMapGetBounds).
    void bounds(float lo[3], float hi[3]) const;
    // The core's gather over the nodes, for ocPhotonMapGather.
    void gather(OCQuery const& q, OCKernel k, OCGatherFunction visit, void* user) const;
    // The last build's radius policy, which a GPU upload reads when the map has deposits
    // (plan-m3 graft 12).
    OCRadiusPolicy policy() const { return policy_; }

  private:
    void discard() noexcept; // clear() without the generation

    oc::detail::OverwriteBuffer<oc::PhotonNode> nodes_;
    oc::detail::OverwriteBuffer<uint8_t> records_;
    oc::detail::OverwriteBuffer<oc::PhotonTime> times_;
    oc::Vec3f lo_{oc::detail::kInfinity}, hi_{-oc::detail::kInfinity};
    uint32_t record_bytes_ = 0;
    uint32_t generation_ = 0;
    OCRadiusPolicy policy_ = OC_RADIUS_KNN;
};

OC_API_NAMESPACE_END
