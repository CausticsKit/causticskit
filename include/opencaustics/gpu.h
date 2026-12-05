// What a host's device programs read and write through its launch params. No CUDA or OptiX
// include, so the host code that fills the params takes them too.
#pragma once

#include <opencaustics/guide.h>
#include <opencaustics/records.h>

#include <cstdint>
#include <type_traits>

OC_NAMESPACE_BEGIN
namespace optix {

// A GPU photon map, as oc::optix's programs read it. A device-built map has no kd order, so
// it is no PhotonMapView: oc::pick and oc::gather would find nothing in it.
template <class R> struct Photons {
    PhotonNode const* nodes = nullptr;
    R const* records = nullptr;
    PhotonTime const* times = nullptr; // a timed map's
    uint64_t handle = 0;               // OptixTraversableHandle: an IAS or a bare GAS
    uint32_t n = 0;                    // 0: no map, which a host may bind (mr-sanders 4cf0b4c)
};

} // namespace optix

namespace gpu {

// Where a wave's device programs leave their deposits, slot i for the wave's photon i
// (mr-sanders PhotonStage's out, times and stored), until gpu::Deposits compacts them.
template <class R> struct DepositSlots {
    PhotonNode* nodes = nullptr;
    R* records = nullptr;
    PhotonTime* times = nullptr; // a timed pass's
    uint8_t* stored = nullptr;   // 1 where a slot holds a deposit
    uint32_t n = 0;

    // mr-sanders' deposit (shade.cu:1043-1046). The node's reserved fields are zeroed, as a
    // CPU pass's; a timed pass's time is t, or without one the whole shutter, as
    // Pass::Block::push's.
    OC_HD void store(uint32_t i, Deposit const& d, R const& r,
                     PhotonTime const* t = nullptr) const {
        PhotonNode node;
        node.pos = d.pos;
        node.radius = d.radius;
        node.host_bits = d.host_bits;
        nodes[i] = node;
        records[i] = r;
        if (times)
            times[i] = t ? *t : PhotonTime{};
        stored[i] = 1;
    }
};

} // namespace gpu

// Launch params are copied as bytes, and a host binds a field as an OptiX bound value by its
// offsetof: mr-sanders binds its map's count and times (path_pool.cpp:1406-1431), which are
// Photons' n and times.
static_assert(std::is_standard_layout_v<optix::Photons<RgbPhoton>> &&
                  std::is_trivially_copyable_v<optix::Photons<RgbPhoton>>,
              "a launch param");
static_assert(std::is_standard_layout_v<BeamMapView<RgbBeam>> &&
                  std::is_trivially_copyable_v<BeamMapView<RgbBeam>>,
              "a launch param");
static_assert(std::is_standard_layout_v<gpu::DepositSlots<RgbPhoton>> &&
                  std::is_trivially_copyable_v<gpu::DepositSlots<RgbPhoton>>,
              "a launch param");
static_assert(std::is_standard_layout_v<guide::GuideView> &&
                  std::is_trivially_copyable_v<guide::GuideView>,
              "a launch param");
static_assert(std::is_standard_layout_v<guide::FeedbackView> &&
                  std::is_trivially_copyable_v<guide::FeedbackView>,
              "a launch param");

OC_NAMESPACE_END
