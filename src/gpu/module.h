// The library's OptiX modules (optix_pairs.cu, optix_picks.cu), each linked into pipelines of one
// raygen and one hit group for one kind of launch.
#pragma once

#include <cstddef>
#include <cstdint>

#include "accel.h"
#include "pairs_module.h"

CSK_NAMESPACE_BEGIN
namespace detail {

class Module {
  public:
    // A pipeline: its module's PTX, its launch params' size, payload and attribute words, and its
    // programs; one miss program.
    struct Layout {
        unsigned char const* ptx;
        std::size_t const* ptx_size;
        std::size_t params_bytes;
        uint32_t payload, attributes;
        char const *raygen, *intersection, *anyhit;
    };

    // A photon map's find and a beam map's, each in a pipeline of its own, so the photon find's
    // is the one GN8m measured (oc-work GN8m amendment 5).
    static Layout const kPairs, kBeamPairs;
    // A photon map's pick, as optix::pick with seen.
    static Layout const kPicks;

    // Throws a Failure.
    Module(CSKDeviceImpl* d, Layout const& l);
    ~Module();
    Module(Module const&) = delete;
    Module& operator=(Module const&) = delete;

    // Queues the launch over n indices on the device's stream, after a kernel that stores the
    // params there: its arguments are copied when it is queued, so neither waits.
    void launch(PairParams const& p, uint32_t n);
    void launch(PickParams const& p, uint32_t n);

  private:
    template <class P> void run(P const& p, uint32_t n);
    void create(Layout const& l);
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
