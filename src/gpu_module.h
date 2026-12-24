// The library's OptiX modules (optix_pairs.cu, optix_picks.cu), each linked into pipelines of one
// raygen and one hit group for one kind of launch.
#pragma once

#include <cstddef>
#include <cstdint>

#include "gpu_accel.h"
#include "gpu_pairs_module.h"

CSK_NAMESPACE_BEGIN
namespace detail {

class Module {
  public:
    // What defines a pipeline: the PTX of its module, the size of its launch params, its payload
    // and attribute words, and its programs. Every pipeline has the one miss program.
    struct Layout {
        unsigned char const* ptx;
        std::size_t const* ptx_size;
        std::size_t params_bytes;
        uint32_t payload, attributes;
        char const *raygen, *intersection, *anyhit;
        bool instances = false; // traces an IAS over GASes too
    };

    // The finds, each in its own pipeline: over a photon map, over a PerQuery photon map, over a
    // beam map by windows, over a beam map at points, and the ray find.
    static Layout const kPairs, kPairsByDeposit, kBeamPairs, kBeamPointPairs, kRayPairs;
    // The pick of a photon map (optix::pick with seen).
    static Layout const kPicks;

    // Throws a Failure.
    Module(CSKDeviceImpl* d, Layout const& l);
    ~Module();
    Module(Module const&) = delete;
    Module& operator=(Module const&) = delete;

    // Queues on the stream of the device a kernel that stores `p` (PairParams or PickParams) on
    // the device, then the launch over n indices. `p` is copied when queued, so nothing waits.
    template <class P> void launch(P const& p, uint32_t n);
    // Ensures at least n hit-group records, all copies of the hit group's record, so that an
    // instance with an SBT offset below n reads it. Throws a Failure.
    void hit_records(uint32_t n);

  private:
    void create(Layout const& l);
    void sbt_records(uint32_t n);
    void destroy() noexcept;

    static constexpr int kGroups = 3; // the raygen, the miss, the hit group

    CSKDeviceImpl* const device;
    OptixModule module = nullptr;
    OptixProgramGroup groups[kGroups] = {};
    OptixPipeline pipeline = nullptr;
    DeviceMemory records, params;
    OptixShaderBindingTable sbt{};
};

} // namespace detail
CSK_NAMESPACE_END
