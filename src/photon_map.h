// The CPU photon map: a balanced kd build [Jen01c 2.2.2] over the split layout (Q17), radii by
// policy, time widths and reach.
#pragma once

#include <causticskit/photon.h>

#include <cstdint>

#include "object.h"
#include "pass.h"

CSK_NAMESPACE_BEGIN
namespace detail {

// The build's Knn radius stage on a GPU device (gpu/photon_map.cpp), for n > 0 nodes and
// knn < kKnnHeap neighbours (knn.h): it holds 28 B a deposit meanwhile and waits for its
// stream, and radii[i] is node i's, the CPU stage's (knn_radius2). Throws a Failure.
void gpu_knn_radii(CSKDeviceImpl* gpu, PhotonNode const* nodes, uint32_t n, uint32_t knn,
                   float cap2, float* radii);

} // namespace detail
CSK_NAMESPACE_END

CSK_API_NAMESPACE_BEGIN

struct CSKPhotonMapImpl : csk::detail::Object {
    explicit CSKPhotonMapImpl(CSKDeviceImpl* d) : Object(d), nodes_(d), records_(d), times_(d) {}

    // Empties the map and bumps its generation: what every cskPhotonMapBuild does first, so
    // a refused or failed build leaves it empty.
    void clear() noexcept;
    // Takes the pass's deposits into the cleared map; on any failure the map is left empty
    // and the failure thrown. A build adds to the device's stats "photon_map.deposits",
    // "photon_map.build_seconds" and its phases' seconds (cskDeviceGetStat). With `gpu`, a GPU
    // device, cskPhotonMapBuildWith.
    void build(CSKPassImpl& pass, CSKRadiusDesc const& radius, CSKDeviceImpl* gpu = nullptr);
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

    // A GPU map's download (gpu/photon_map.cpp): the cleared map's arrays for n deposits in
    // kd order, with their records and, if timed, times, for the caller to fill; then take()
    // sets what a build would. Throws a Failure; the caller clears the map on any failure.
    struct Arrays {
        csk::PhotonNode* nodes;
        uint8_t* records;
        csk::PhotonTime* times;
    };
    Arrays receive(uint32_t n, uint32_t record_bytes, bool timed);
    void take(float const lo[3], float const hi[3], CSKRadiusPolicy policy,
              uint32_t generation) noexcept;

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
