// The buffer of cskGpuPhotonMapFindPairs and cskGpuBeamMapFindPairs, cskGpuPhotonMapPick's
// object, and the library's OptiX pipelines each holds for a map with an IAS or GAS (module.h).
#pragma once

#include <causticskit/causticskit_gpu.h>

#include <cstdint>
#include <memory>

#include "../object.h"
#include "device.h"
#include "module.h"
#include "photon_map.h"

CSK_API_NAMESPACE_BEGIN

struct CSKGpuBeamMapImpl;
struct CSKGpuGuideImpl;

struct CSKGpuPairsImpl : csk::detail::Object {
    // Throws a Failure.
    CSKGpuPairsImpl(CSKDeviceImpl* d, uint32_t capacity);
    ~CSKGpuPairsImpl();

    // cskGpuPhotonMapFindPairs after its argument checks; throws a Failure.
    void find(CSKGpuPhotonMapImpl const& map, CSKGpuQueries const& q, CSKPhotonRangeFunction use,
              void* user);
    // cskGpuBeamMapFindPairs after its argument checks; throws a Failure.
    void find(CSKGpuBeamMapImpl const& map, CSKGpuBeamQueries const& q, CSKPhotonRangeFunction use,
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
                 csk::detail::Module::Layout const& layout, CSKPhotonRangeFunction use, void* user,
                 Launch&& launch);

    // Grows the buffer to hold n pairs, at least doubling where the device allows it.
    void grow(uint64_t n, char const* what);

    csk::detail::DeviceMemory pairs_, counter_;
    uint64_t capacity_ = 0;
    uint32_t count_ = 0;        // the last batch's
    uint64_t run_ = UINT64_MAX; // queries a batch: 2^30 once an OptiX find caps it, halved by
                                // refusals (run_passes)
    // Each made at its first find over deposits or beams.
    std::unique_ptr<csk::detail::Module> photons_, beams_;
};

struct CSKGpuPicksImpl : csk::detail::Object {
    explicit CSKGpuPicksImpl(CSKDeviceImpl* d);
    ~CSKGpuPicksImpl();

    // cskGpuPhotonMapPick after its argument checks; throws a Failure.
    void pick(CSKGpuPhotonMapImpl const& map, CSKGpuQueries const& q, CSKGpuPickDesc const& d,
              CSKGpuGuideImpl const* guide);

  private:
    std::unique_ptr<csk::detail::Module> pipeline_; // made at its first OptiX pick
};

CSK_API_NAMESPACE_END
