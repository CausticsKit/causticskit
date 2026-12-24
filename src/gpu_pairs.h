// The pair buffer of the GPU finds (cskPhotonMapFindPairs, cskPhotonMapFindRayPairs,
// cskBeamMapFindPairs, cskBeamMapFindPointPairs), and the OptiX pipelines it holds for maps with
// an IAS or GAS (gpu_module.h).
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

    // The finds, after the argument checks of their C entry points. Each throws a Failure.
    void find(csk::detail::GpuPhotonMap const& map, CSKGpuQueries const& q, CSKRangeFunction use,
              void* user);
    void find(csk::detail::GpuBeamMap const& map, CSKGpuBeamQueries const& q, CSKRangeFunction use,
              void* user);
    void find(csk::detail::GpuBeamMap const& map, CSKGpuQueries const& q, CSKRangeFunction use,
              void* user);
    void find(csk::detail::GpuPhotonMap const& map, CSKGpuRayQueries const& q, CSKRangeFunction use,
              void* user);
    CSKGpuPairsData data() const { return {static_cast<uint32_t const*>(pairs_.get()), count_}; }

  private:
    // Runs a find over `count` queries in batches (run_passes), on a map of `items` deposits or
    // beams. launch(first, n, sink) queues the search of queries [first, first + n), or runs it
    // and returns the pair count it read back. With an OptiX `pipeline`, n is at most 2^30, and
    // the pipeline is created from `layout` if the map has items, with `hits` hit-group records.
    template <class Launch>
    void batches(char const* what, uint64_t count, uint32_t items,
                 std::unique_ptr<csk::detail::Module>* pipeline,
                 csk::detail::Module::Layout const& layout, CSKRangeFunction use, void* user,
                 Launch&& launch, uint32_t hits = 1);

    // Grows the buffer to hold n pairs. It at least doubles if the device has the memory.
    void grow(uint64_t n, char const* what);

    // counter_: the pairs found, then the marked windows and the pair stretch of a window find
    // (mark). order_: the Morton order of a find's queries or of a beam map's pieces.
    csk::detail::DeviceMemory pairs_, counter_, order_;
    // Scratch of a window find (cskBeamMapFindPairs), kept for later finds. cut_: the piece counts
    // and offsets of the windows, then CUB's scratch.
    csk::detail::DeviceMemory marked_, reach_, cut_, windows_, boxes_;
    uint32_t reached_ = 0; // the generation of the beam map whose reach is in reach_
    // The generation and piece count of the beam map whose pieces last ran a second search, and
    // the Morton order of those pieces (`index`, in order_) if not null.
    struct {
        uint32_t generation = 0, n = 0;
        uint32_t const* index = nullptr;
    } ordered_;
    uint64_t capacity_ = 0;
    uint32_t count_ = 0;        // the pairs of the last batch
    uint64_t run_ = UINT64_MAX; // queries per batch: capped by an OptiX find, halved after a
                                // refusal (run_passes)
    // The pipeline of each kind of find, created at its first find.
    std::unique_ptr<csk::detail::Module> photons_, by_deposit_, beams_, beam_points_, rays_;
};

CSK_API_NAMESPACE_END
