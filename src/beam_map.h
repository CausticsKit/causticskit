// Photon beams on the CPU: an Embree 4 user-geometry BVH over the segments (mr-sanders
// photon_beams.cpp), time widths, and a gather that hands every hit to the host.
#pragma once

#include <cstdint>
#include <memory>

#include "object.h"
#include "pass.h"

OC_API_NAMESPACE_BEGIN

struct OCBeamMapImpl : oc::detail::Object {
    // Creates its RTCDevice, or retains desc.rtc_device.
    OCBeamMapImpl(OCDeviceImpl* d, OCBeamMapDesc const& desc);
    ~OCBeamMapImpl();

    // Empties the map and bumps its generation: what every ocBeamMapBuild does first, so a
    // refused or failed build leaves it empty.
    void clear() noexcept;
    // Takes the pass's deposits into the cleared map; on any failure the map is left empty
    // and the failure thrown.
    void build(OCPassImpl& pass, float max_radius);
    OCBeamMapData data() const;
    void gather(OCBeamQuery const& q, OCBeamVisitFunction visit, void* user) const;

  private:
    struct State;
    std::unique_ptr<State> s_; // Embree's types stay out of this header
};

OC_API_NAMESPACE_END
