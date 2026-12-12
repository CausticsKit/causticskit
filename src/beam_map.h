// Photon beams [Jar11 7.3, CK20 6.2] on the CPU: a BVH over the segments and a gather that
// hands every hit to the host.
#pragma once

#include <cstdint>
#include <memory>

#include "object.h"
#include "pass.h"

CSK_API_NAMESPACE_BEGIN

// The calls of both devices; each throws a Failure.
struct CSKBeamMapImpl : csk::detail::Object {
    using Object::Object;

    // Empties the map: what every build does first.
    virtual void clear() noexcept = 0;
    // A failure leaves the map empty.
    virtual void build(CSKBeamDepositsImpl* store) = 0;
    virtual CSKBeamMapData data() const = 0;
};

CSK_API_NAMESPACE_END

CSK_NAMESPACE_BEGIN
namespace detail {

struct CpuBeamMap final : CSKBeamMapImpl {
    // Creates its RTCDevice, or retains desc.rtc_device.
    CpuBeamMap(CSKDeviceImpl* d, CSKBeamMapDesc const& desc);
    ~CpuBeamMap() override;

    // Bumps the generation.
    void clear() noexcept override;
    void build(CSKBeamDepositsImpl* store) override;
    CSKBeamMapData data() const override;
    void gather(CSKBeamQuery const& q, CSKBeamVisitFunction visit, void* user) const;

    // A GPU map's download: the cleared map's arrays for n beams, checked already, with their
    // records and, if timed, times, for the caller to fill; then take() cuts them and builds the
    // BVH as build() does, under footprint f, at the generation given. Each throws a Failure; the
    // caller clears the map on any failure.
    struct Arrays {
        uint8_t *headers, *records;
        PhotonTime* times;
    };
    Arrays receive(uint32_t n, uint32_t record_bytes, bool timed);
    void take(CSKPixelFootprint const& f, uint32_t generation);

  private:
    struct State;
    std::unique_ptr<State> s_; // Embree's types stay out of this header
};

} // namespace detail
CSK_NAMESPACE_END
