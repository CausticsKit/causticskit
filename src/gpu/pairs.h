// The buffer of cskGpuPhotonMapFindPairs and cskGpuBeamMapFindPairs, and the library's OptiX
// pipeline that finds pairs in a map with an IAS or GAS (optix_pairs.cu).
#pragma once

#include <causticskit/causticskit_gpu.h>

#include <cstdint>
#include <memory>

#include "../object.h"
#include "beam_map.h"
#include "device.h"
#include "photon_map.h"

CSK_API_NAMESPACE_BEGIN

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
    struct Pipeline;

    // Either find's batches over `count` queries, in a map of `items` deposits or beams, by
    // run_passes: launch(first, n, sink) queues the search of queries [first, first + n), by the
    // OptiX pipeline where `optix`. `what` names the entry point in failures.
    template <class Launch>
    void batches(char const* what, uint64_t count, uint32_t items, bool optix,
                 CSKPhotonRangeFunction use, void* user, Launch&& launch);

    // Grows the buffer to hold n pairs, at least doubling where the device allows it.
    void grow(uint64_t n, char const* what);

    csk::detail::DeviceMemory pairs_, counter_;
    uint64_t capacity_ = 0;
    uint32_t count_ = 0;        // the last batch's
    uint64_t run_ = UINT64_MAX; // queries a batch: 2^30 once an OptiX find caps it, halved by
                                // refusals (run_passes)
    std::unique_ptr<Pipeline> pipeline_;
};

CSK_API_NAMESPACE_END
