// The buffer of cskPhotonMapFindPairs and cskBeamMapFindPairs, and the library's OptiX
// pipelines it holds for a map with an IAS or GAS (gpu_module.h).
#pragma once

#include <causticskit/causticskit.h>

#include <cstdint>
#include <memory>

#include "gpu_device.h"
#include "gpu_module.h"
#include "gpu_photon_map.h"
#include "object.h"

CSK_NAMESPACE_BEGIN
namespace detail {
struct GpuBeamMap;
} // namespace detail
CSK_NAMESPACE_END

CSK_API_NAMESPACE_BEGIN

struct CSKGpuPairsImpl : csk::detail::Object {
    // Throws a Failure.
    CSKGpuPairsImpl(CSKDeviceImpl* d, uint32_t capacity);
    ~CSKGpuPairsImpl();

    // cskPhotonMapFindPairs and cskBeamMapFindPairs after their argument checks; throw a Failure.
    void find(csk::detail::GpuPhotonMap const& map, CSKGpuQueries const& q, CSKRangeFunction use,
              void* user);
    void find(csk::detail::GpuBeamMap const& map, CSKGpuBeamQueries const& q, CSKRangeFunction use,
              void* user);
    CSKGpuPairsData data() const { return {static_cast<uint32_t const*>(pairs_.get()), count_}; }

  private:
    // Either find's batches over `count` queries, in a map of `items` deposits or beams, by
    // run_passes: launch(first, n, sink) queues the search of queries [first, first + n). Given
    // `pipeline`, an OptiX one, n is at most 2^30, and a map with items has it made from `layout`
    // once the last batch is cleared. `what` names the entry point in failures.
    template <class Launch>
    void batches(char const* what, uint64_t count, uint32_t items,
                 std::unique_ptr<csk::detail::Module>* pipeline,
                 csk::detail::Module::Layout const& layout, CSKRangeFunction use, void* user,
                 Launch&& launch);

    // Grows the buffer to hold n pairs, at least doubling where the device allows it.
    void grow(uint64_t n, char const* what);

    csk::detail::DeviceMemory pairs_, counter_;
    uint64_t capacity_ = 0;
    uint32_t count_ = 0;        // the last batch's
    uint64_t run_ = UINT64_MAX; // queries a batch: capped by an OptiX find, halved by refusals
                                // (run_passes)
    // Each made at its first find over deposits, a PerQuery map's or beams.
    std::unique_ptr<csk::detail::Module> photons_, by_deposit_, beams_;
};

CSK_API_NAMESPACE_END
