// Photon beams on the CPU: an Embree 4 user-geometry BVH over the segments (mr-sanders
// photon_beams.cpp), time widths, and a gather that hands every hit to the host.
#pragma once

#include <cstdint>
#include <memory>

#include "object.h"
#include "pass.h"

CSK_API_NAMESPACE_BEGIN

struct CSKBeamMapImpl : csk::detail::Object {
    // Creates its RTCDevice, or retains desc.rtc_device.
    CSKBeamMapImpl(CSKDeviceImpl* d, CSKBeamMapDesc const& desc);
    ~CSKBeamMapImpl();

    // Empties the map and bumps its generation: what every cskBeamMapBuild does first, so a
    // refused or failed build leaves it empty.
    void clear() noexcept;
    // Takes the pass's deposits into the cleared map; on any failure the map is left empty
    // and the failure thrown.
    void build(CSKPassImpl& pass, float max_radius);
    CSKBeamMapData data() const;
    void gather(CSKBeamQuery const& q, CSKBeamVisitFunction visit, void* user) const;

  private:
    struct State;
    std::unique_ptr<State> s_; // Embree's types stay out of this header
};

CSK_API_NAMESPACE_END
