// Photon beams [Jar11 7.3, CK20 6.2] on the CPU: a BVH over the segments, time
// widths, and a gather that hands every hit to the host.
#pragma once

#include <cstdint>
#include <memory>

#include "object.h"
#include "pass.h"

CSK_API_NAMESPACE_BEGIN

struct CSKGpuPairsImpl;

// Each call throws a Failure; one the map's device cannot do refuses.
struct CSKBeamMapImpl : csk::detail::Object {
    using Object::Object;

    // Empties the map: what every build does first.
    virtual void clear() noexcept = 0;
    // A failure leaves the map empty.
    virtual void build(CSKBeamDepositsImpl* store, float max_radius) = 0;
    virtual CSKBeamMapData data() const = 0;

    virtual void gather(CSKBeamQuery const&, CSKBeamVisitFunction, void*) const {
        csk::detail::wrong_device("cskBeamMapGather");
    }
    virtual void build_arrays(CSKGpuBeamArrays const*, float) {
        csk::detail::wrong_device("cskBeamMapBuildArrays");
    }
    virtual void upload(CSKBeamMapData const&) { csk::detail::wrong_device("cskBeamMapUpload"); }
    virtual void find_pairs(CSKGpuBeamQueries const&, CSKGpuPairsImpl&, CSKRangeFunction,
                            void*) const {
        csk::detail::wrong_device("cskBeamMapFindPairs");
    }
};

CSK_API_NAMESPACE_END

CSK_NAMESPACE_BEGIN
namespace detail {

// A build's beam store and max_radius (> 0), after the map is emptied.
void check_beam_build(Object const& map, Store const* store, float max_radius, char const* what);

struct CpuBeamMap final : CSKBeamMapImpl {
    // Creates its RTCDevice, or retains desc.rtc_device.
    CpuBeamMap(CSKDeviceImpl* d, CSKBeamMapDesc const& desc);
    ~CpuBeamMap() override;

    // Bumps the generation.
    void clear() noexcept override;
    void build(CSKBeamDepositsImpl* store, float max_radius) override;
    CSKBeamMapData data() const override;
    void gather(CSKBeamQuery const& q, CSKBeamVisitFunction visit, void* user) const override;

  private:
    struct State;
    std::unique_ptr<State> s_; // Embree's types stay out of this header
};

} // namespace detail
CSK_NAMESPACE_END
