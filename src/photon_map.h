// The CPU photon map: mr-sanders' kd build over the split layout (Q17), radii by policy,
// time widths and reach.
#pragma once

#include <causticskit/photon.h>

#include <cstdint>

#include "object.h"
#include "pass.h"

CSK_API_NAMESPACE_BEGIN

struct CSKPhotonMapImpl : csk::detail::Object {
    explicit CSKPhotonMapImpl(CSKDeviceImpl* d) : Object(d), nodes_(d), records_(d), times_(d) {}

    // Empties the map and bumps its generation: what every cskPhotonMapBuild does first, so
    // a refused or failed build leaves it empty.
    void clear() noexcept;
    // Takes the pass's deposits into the cleared map; on any failure the map is left empty
    // and the failure thrown. A build adds to the device's stats "photon_map.deposits",
    // "photon_map.build_seconds" and its phases' seconds (cskDeviceGetStat).
    void build(CSKPassImpl& pass, CSKRadiusDesc const& radius);
    // cskPhotonMapRunPasses after its argument checks.
    void run(CSKPassImpl& pass, CSKRadiusDesc const& radius, uint64_t count,
             CSKPhotonRangeFunction trace, CSKPhotonRangeFunction use, void* user);
    CSKPhotonMapData data() const;
    // The deposits' bounding box, lo > hi when empty (cskPhotonMapGetBounds).
    void bounds(float lo[3], float hi[3]) const;
    // The core's gather over the nodes, for cskPhotonMapGather.
    void gather(CSKQuery const& q, CSKKernel k, CSKGatherFunction visit, void* user) const;
    // The last build's radius policy, which a GPU upload reads when the map has deposits
    // (plan-m3 graft 12).
    CSKRadiusPolicy policy() const { return policy_; }

  private:
    void discard() noexcept; // clear() without the generation

    csk::detail::OverwriteBuffer<csk::PhotonNode> nodes_;
    csk::detail::OverwriteBuffer<uint8_t> records_;
    csk::detail::OverwriteBuffer<csk::PhotonTime> times_;
    csk::Vec3f lo_{csk::detail::kInfinity}, hi_{-csk::detail::kInfinity};
    uint32_t record_bytes_ = 0;
    uint32_t generation_ = 0;
    CSKRadiusPolicy policy_ = CSK_RADIUS_KNN;
};

CSK_API_NAMESPACE_END
