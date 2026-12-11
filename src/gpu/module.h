// The library's OptiX module (optix_pairs.cu), linked into a pipeline of one raygen and one hit
// group for one kind of launch.
#pragma once

#include <cstddef>
#include <cstdint>

#include "accel.h"
#include "pairs_module.h"

CSK_NAMESPACE_BEGIN
namespace detail {

class Module {
  public:
    // A pipeline: its launch params' variable and size, payload and attribute words, and its
    // programs; one miss program.
    struct Layout {
        char const* params;
        std::size_t params_bytes;
        uint32_t payload, attributes;
        char const *raygen, *intersection, *anyhit;
    };

    // A photon map's find and a beam map's, each alone in its pipeline: beside heavier programs
    // the photon find's took 1.8 times as long (oc-work GN8m amendment 5).
    static Layout const kPairs, kBeamPairs;

    // Throws a Failure.
    Module(CSKDeviceImpl* d, Layout const& l);
    ~Module();
    Module(Module const&) = delete;
    Module& operator=(Module const&) = delete;

    // Queues the launch over n indices on the device's stream, after a kernel that stores the
    // params there: its arguments are copied when it is queued, so neither waits.
    void launch(PairParams const& p, uint32_t n);

  private:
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
