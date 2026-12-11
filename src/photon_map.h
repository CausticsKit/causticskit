// The CPU photon map: a balanced kd build [Jen01c 2.2.2] over the split layout (Q17), radii by
// policy, time widths and reach.
#pragma once

#include <causticskit/photon.h>

#include <cstdint>

#include "object.h"
#include "pass.h"

CSK_NAMESPACE_BEGIN
namespace detail {

// The build's Knn radius stage on a GPU device (gpu_photon_map.cpp), for n > 0 nodes and
// knn < kKnnHeap neighbours (knn.h): it holds 28 B a deposit meanwhile and waits for its
// stream, and radii[i] is node i's, the CPU stage's (knn_radius2). Throws a Failure.
void gpu_knn_radii(CSKDeviceImpl* gpu, PhotonNode const* nodes, uint32_t n, uint32_t knn,
                   float cap2, float* radii);

} // namespace detail
CSK_NAMESPACE_END

CSK_NAMESPACE_BEGIN
namespace detail {

// cskPhotonMapBuild's and RunPasses' argument checks, after the map is emptied.
void check_build(Object const& map, Store const* store, CSKRadiusDesc const* radius,
                 char const* what);
void check_radius(CSKRadiusDesc const* radius);

struct CpuPhotonMap;

} // namespace detail
CSK_NAMESPACE_END

CSK_API_NAMESPACE_BEGIN

struct CSKGpuPairsImpl;
struct CSKGuideImpl;

// Each call throws a Failure; a GPU-only one refuses on a CPU map.
struct CSKPhotonMapImpl : csk::detail::Object {
    using Object::Object;

    // Empties the map: what every build does first.
    virtual void clear() noexcept = 0;
    // A failure leaves the map empty.
    virtual void build(CSKPhotonDepositsImpl* store, CSKRadiusDesc const* radius) = 0;
    virtual void run(CSKPhotonDepositsImpl* store, CSKRadiusDesc const* radius, uint64_t count,
                     CSKRangeFunction trace, CSKRangeFunction use, void* user) = 0;
    virtual CSKPhotonMapData data() const = 0;

    virtual void build_arrays(CSKGpuPhotonArrays const*, CSKRadiusDesc const*) {
        csk::detail::wrong_device("cskPhotonMapBuildArrays");
    }
    virtual void upload(csk::detail::CpuPhotonMap const&) {
        csk::detail::wrong_device("cskPhotonMapUpload");
    }
    virtual void download(csk::detail::CpuPhotonMap&) const {
        csk::detail::wrong_device("cskPhotonMapDownload");
    }
    virtual void copy_from(CSKPhotonMapImpl const&) {
        csk::detail::wrong_device("cskPhotonMapCopyFrom");
    }
    virtual void find_pairs(CSKGpuQueries const&, CSKGpuPairsImpl&, CSKRangeFunction, void*) const {
        csk::detail::wrong_device("cskPhotonMapFindPairs");
    }
    virtual void pick(CSKGpuQueries const&, CSKGpuPickDesc const&, CSKGuideImpl const*) const {
        csk::detail::wrong_device("cskPhotonMapPick");
    }
};

CSK_API_NAMESPACE_END

CSK_NAMESPACE_BEGIN
namespace detail {

struct CpuPhotonMap final : CSKPhotonMapImpl {
    // knn: desc's knn_device, a GPU device or null, which the map keeps alive.
    CpuPhotonMap(CSKDeviceImpl* d, CSKDeviceImpl* knn);
    ~CpuPhotonMap() override;

    // Bumps the generation.
    void clear() noexcept override;
    // Adds to the device's stats "photon_map.deposits", "photon_map.build_seconds" and its
    // phases' seconds.
    void build(CSKPhotonDepositsImpl* store, CSKRadiusDesc const* radius) override;
    void run(CSKPhotonDepositsImpl* store, CSKRadiusDesc const* radius, uint64_t count,
             CSKRangeFunction trace, CSKRangeFunction use, void* user) override;
    CSKPhotonMapData data() const override;
    // The last build's radius policy, which a GPU upload reads (plan-m3 graft 12).
    CSKRadiusPolicy policy() const { return policy_; }

    // A GPU map's download: the cleared map's arrays for n deposits in kd order, with their
    // records and, if timed, times, for the caller to fill; then take() sets what a build would.
    // Throws a Failure; the caller clears the map on any failure.
    struct Arrays {
        PhotonNode* nodes;
        uint8_t* records;
        PhotonTime* times;
    };
    Arrays receive(uint32_t n, uint32_t record_bytes, bool timed);
    void take(float const lo[3], float const hi[3], CSKRadiusPolicy policy,
              uint32_t generation) noexcept;

  private:
    // build() over the pass, cleared first.
    void build(Pass& pass, CSKRadiusDesc const& radius);
    void discard() noexcept; // clear() without the generation

    CSKDeviceImpl* const knn_;
    OverwriteBuffer<PhotonNode> nodes_;
    OverwriteBuffer<uint8_t> records_;
    OverwriteBuffer<PhotonTime> times_;
    Vec3f lo_{kInfinity}, hi_{-kInfinity};
    uint32_t record_bytes_ = 0;
    uint32_t generation_ = 0;
    CSKRadiusPolicy policy_ = CSK_RADIUS_KNN;
};

} // namespace detail
CSK_NAMESPACE_END
