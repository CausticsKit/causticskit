// The CPU photon map: the photons in Morton order with their tree (tree.h), their radii by policy
// and their time widths.
#pragma once

#include <causticskit/photon.h>

#include <cstdint>

#include "object.h"
#include "pass.h"

CSK_NAMESPACE_BEGIN
namespace detail {

// Runs the Knn radius stage of a build on a GPU device (gpu_photon_map.cpp), for m.n > 0 photons,
// `nodes` nodes and knn < kKnnMost neighbours (knn.h). balls (the photons of m) get the same radii
// as on the CPU (knn_radius2). Throws a Failure.
void gpu_knn_radii(CSKDeviceImpl* gpu, PhotonMapView<uint8_t> const& m, uint32_t nodes,
                   uint32_t knn, float cap2, PhotonBall* balls);

} // namespace detail
CSK_NAMESPACE_END

CSK_NAMESPACE_BEGIN
namespace detail {

// The argument checks of cskPhotonMapBuild and cskPhotonMapRunPasses, after the map is emptied.
void check_build(Object const& map, Store const* store, CSKRadiusDesc const* radius,
                 char const* what);
void check_radius(CSKRadiusDesc const* radius);

} // namespace detail
CSK_NAMESPACE_END

CSK_API_NAMESPACE_BEGIN

// The interface that the CPU and GPU photon maps share. Errors are thrown as a Failure.
struct CSKPhotonMapImpl : csk::detail::Object {
    using Object::Object;

    // Empties the map. Every build does this first.
    virtual void clear() noexcept = 0;
    // A failure leaves the map empty.
    virtual void build(CSKPhotonDepositsImpl* store, CSKRadiusDesc const* radius) = 0;
    virtual void run(CSKPhotonDepositsImpl* store, CSKRadiusDesc const* radius, uint64_t count,
                     CSKRangeFunction trace, CSKRangeFunction use, void* user) = 0;
    virtual CSKPhotonMapData data() const = 0;
};

CSK_API_NAMESPACE_END

CSK_NAMESPACE_BEGIN
namespace detail {

struct CpuPhotonMap final : CSKPhotonMapImpl {
    // knn is the desc's knn_device: a GPU device, which the map keeps alive, or null.
    CpuPhotonMap(CSKDeviceImpl* d, CSKDeviceImpl* knn);
    ~CpuPhotonMap() override;

    // Bumps the generation.
    void clear() noexcept override;
    // Adds the deposits, the build seconds and the seconds of each phase to the device's stats.
    void build(CSKPhotonDepositsImpl* store, CSKRadiusDesc const* radius) override;
    void run(CSKPhotonDepositsImpl* store, CSKRadiusDesc const* radius, uint64_t count,
             CSKRangeFunction trace, CSKRangeFunction use, void* user) override;
    CSKPhotonMapData data() const override;
    // The radius policy of the last build, which a GPU upload reads.
    CSKRadiusPolicy policy() const { return policy_; }

    // Downloads a GPU map. receive() clears the map and returns arrays of the sizes in d for the
    // caller to fill, and take() then sets the rest of what a build sets. receive() throws a
    // Failure, and the caller clears the map on any failure.
    struct Arrays {
        PhotonBall* balls;
        PhotonNode* nodes;
        uint16_t* bits;
        uint8_t* records;
        PhotonTime* times;
    };
    Arrays receive(CSKPhotonMapData const& d);
    void take(CSKPhotonMapData const& d) noexcept;

  private:
    // build() over the pass. The caller empties the map first.
    void build(Pass& pass, CSKRadiusDesc const& radius);
    // clear() that keeps the memory of the arrays for the next build.
    void empty() noexcept;
    void discard() noexcept; // clear() without a new generation

    CSKDeviceImpl* const knn_;
    OverwriteBuffer<PhotonBall> balls_;
    OverwriteBuffer<PhotonNode> nodes_;
    OverwriteBuffer<uint16_t> bits_;
    OverwriteBuffer<uint8_t> records_;
    OverwriteBuffer<PhotonTime> times_;
    PhotonBox root_;
    uint32_t record_bytes_ = 0;
    uint32_t generation_ = 0;
    CSKRadiusPolicy policy_ = CSK_RADIUS_KNN;
};

} // namespace detail
CSK_NAMESPACE_END
