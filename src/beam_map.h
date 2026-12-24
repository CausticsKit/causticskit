// Photon beams [Jar11 7.3, CK20 6.2] on the CPU: a BVH over the beams and a gather that
// passes every hit to the host.
#pragma once

#include <cstdint>
#include <memory>

#include "object.h"
#include "pass.h"

CSK_API_NAMESPACE_BEGIN

// The interface that the CPU and GPU beam maps share. Errors are thrown as a Failure.
struct CSKBeamMapImpl : csk::detail::Object {
    using Object::Object;

    // Empties the map. Every build does this first.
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
    void gather(CSKPointQuery const& q, CSKBeamPointVisitFunction visit, void* user) const;

    // Downloads a GPU map. receive() clears the map and returns arrays for the caller to fill
    // with n validated beams, their records and, if timed, times. take() then builds as build()
    // does, with footprint f and the given generation. On a Failure the caller clears the map.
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
