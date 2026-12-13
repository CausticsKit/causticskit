// cskPhotonMapFindPairs: every (query, deposit) pair csk::gather visits, appended to a buffer
// the host's kernels read, by the kd walk or the library's OptiX module; cskBeamMapFindPairs,
// every (query, beam) pair cskBeamMapGather visits, by either; and cskPhotonMapPick, a query's
// csk::pick [CK20 6.1], by either.
#include "gpu_pairs.h"

#include <causticskit/causticskit.hpp> // detail::view

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cuda_runtime_api.h>
#include <limits>
#include <string>

#include "gpu_beam_map.h"
#include "gpu_store.h"
#include "guiding.h"
#include "run_passes.h"

CSK_API_NAMESPACE_BEGIN

using csk::detail::check_cuda;
using csk::detail::DeviceMemory;
using csk::detail::Failure;
using csk::detail::stream;

namespace {

constexpr std::size_t kPairBytes = 2 * sizeof(uint32_t);

static_assert(sizeof(CSKBeamQuery) == 11 * sizeof(float) && offsetof(CSKBeamQuery, dir) == 12 &&
                  offsetof(CSKBeamQuery, t_near) == 24 && offsetof(CSKBeamQuery, time) == 40,
              "BeamFind::query's eleven floats");

csk::detail::QueryArrays query_arrays(CSKGpuQueries const& q) {
    csk::detail::QueryArrays a{};
    a.x = reinterpret_cast<unsigned char const*>(q.x);
    a.r = reinterpret_cast<unsigned char const*>(q.r);
    a.time = reinterpret_cast<unsigned char const*>(q.time);
    a.x_stride = q.x_stride ? q.x_stride : uint32_t{3 * sizeof(float)};
    a.r_stride = q.r_stride ? q.r_stride : uint32_t{sizeof(float)};
    a.time_stride = q.time_stride ? q.time_stride : uint32_t{sizeof(float)};
    return a;
}

csk::detail::NodeMap node_map(csk::detail::GpuPhotonMap const& map, CSKPhotonMapData const& m) {
    auto const pitch = static_cast<uint32_t>(map.pitch());
    return {static_cast<unsigned char const*>(m.photons),
            reinterpret_cast<csk::PhotonTime const*>(m.times),
            map.gas(),
            m.count,
            pitch,
            pitch - static_cast<uint32_t>(sizeof(csk::PhotonNode))};
}

// A find's map, which must call each primitive's any-hit once (optix_programs.h).
void check_any_hit(csk::detail::MapDesc const& d, char const* what) {
    if (d.accel != CSK_GPU_ACCEL_NONE &&
        ((d.geometry_flags & OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT) ||
         !(d.geometry_flags & OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL)))
        throw Failure(CSK_ERROR_UNSUPPORTED,
                      std::string(what) + ": a map whose geometry flags skip its any-hit or may "
                                          "call it twice");
}

} // namespace

CSKGpuPairsImpl::CSKGpuPairsImpl(CSKDeviceImpl* d, uint32_t capacity) : Object(d) {
    csk::detail::Scope const s(*d->gpu);
    counter_.allocate(device, sizeof(unsigned long long), sizeof(unsigned long long),
                      "a GPU pairs' count");
    if (capacity) {
        pairs_.allocate(device, capacity * kPairBytes, csk::detail::kStoreAlign, "GPU pairs");
        capacity_ = capacity;
    }
}

CSKGpuPairsImpl::~CSKGpuPairsImpl() = default;

void CSKGpuPairsImpl::grow(uint64_t n, char const* what) {
    constexpr uint64_t kMost = std::numeric_limits<uint32_t>::max();
    if (n > kMost)
        throw Failure(CSK_ERROR_CAPACITY,
                      std::string(what) + ": a batch of more than 2^32 - 1 pairs");
    // At least doubling, as cskBeamDepositsCompact grows its slots, so that a count a little
    // above the last one's is not searched twice every time. The old buffer is kept until the
    // new one is had, for the halved batch a refusal leads to.
    uint64_t const doubled = (std::min)((std::max)(n, 2 * capacity_), kMost);
    DeviceMemory bigger;
    uint64_t size = doubled;
    try {
        bigger.allocate(device, size * kPairBytes, csk::detail::kStoreAlign, "GPU pairs");
    } catch (Failure const& f) {
        if (doubled == n || f.code != CSK_ERROR_OUT_OF_MEMORY)
            throw;
        size = n;
        bigger.allocate(device, size * kPairBytes, csk::detail::kStoreAlign, "GPU pairs");
    }
    pairs_ = std::move(bigger);
    capacity_ = size;
}

template <class Launch>
void CSKGpuPairsImpl::batches(char const* what, uint64_t count, uint32_t items,
                              std::unique_ptr<csk::detail::Module>* pipeline,
                              csk::detail::Module::Layout const& layout, CSKRangeFunction use,
                              void* user, Launch&& launch) {
    count_ = 0;
    // Outside run_passes, whose halving a refused pipeline does not call for.
    if (pipeline && items && !*pipeline)
        *pipeline = std::make_unique<csk::detail::Module>(device, layout);

    // The pairs of queries [first, last), searched while the buffer is too small for them.
    auto const search = [&](uint64_t first, uint64_t last) {
        csk::detail::Scope const back(*device->gpu); // the context use may have changed
        auto const s = stream(*device->gpu);
        auto* const counter = static_cast<unsigned long long*>(counter_.get());
        unsigned long long found = 0;
        for (;;) {
            if (items) {
                check_cuda(cudaMemsetAsync(counter, 0, sizeof(*counter), s), "cudaMemsetAsync");
                launch(static_cast<uint32_t>(first), static_cast<uint32_t>(last - first),
                       csk::detail::PairSink{static_cast<uint32_t*>(pairs_.get()), counter,
                                             capacity_});
                csk::detail::read_back(device, &found, counter, sizeof(found));
            }
            if (found <= capacity_)
                break;
            grow(found, what);
        }
        count_ = static_cast<uint32_t>(found);
    };
    // run_passes' loop: a search out of room is retried over the batch's first half.
    uint64_t first = 0, last = 0;
    std::atomic<bool> retrying{false}; // read by no trace here
    // An OptiX launch has at most 2^30 indices (Programming Guide, Limits).
    if (pipeline)
        run_ = (std::min)(run_, uint64_t{1} << 30);
    try {
        csk::detail::run_passes(
            *device, run_, retrying, true, count, [&] { count_ = 0; },
            [&](uint64_t a, uint64_t b) {
                first = a;
                last = b;
            },
            [&] { search(first, last); },
            [&](uint64_t a, uint64_t b) {
                if (count_)
                    use(user, a, b);
            });
    } catch (...) {
        csk::detail::drain(device);
        count_ = 0;
        throw;
    }
}

void CSKGpuPairsImpl::find(csk::detail::GpuPhotonMap const& map, CSKGpuQueries const& q,
                           CSKRangeFunction use, void* user) {
    char const* const what = "cskPhotonMapFindPairs";
    check_any_hit(map.desc(), what);
    bool const walk = map.desc().accel == CSK_GPU_ACCEL_NONE;
    // The queries own the radius: their balls are boxed, a batch's at a time, and the deposits
    // traced.
    bool const by_deposit = !walk && map.policy() == CSK_RADIUS_PER_QUERY;
    CSKPhotonMapData const m = map.data();
    csk::detail::QueryArrays const queries = query_arrays(q);
    csk::detail::BoxAccel balls;
    uint32_t balls_first = 0, balls_n = 0;
    if (by_deposit)
        run_ = (std::min)(run_, uint64_t{device->gpu->max_primitives_per_gas});
    batches(
        what, q.count, m.count,
        walk         ? nullptr
        : by_deposit ? &by_deposit_
                     : &photons_,
        by_deposit ? csk::detail::Module::kPairsByDeposit : csk::detail::Module::kPairs, use, user,
        [&](uint32_t first, uint32_t n, csk::detail::PairSink const& sink) {
            auto const s = stream(*device->gpu);
            if (walk) {
                check_cuda(csk::detail::find_pairs_kd(csk::detail::view<unsigned char>(m), queries,
                                                      first, n, sink, s),
                           "cskPhotonMapFindPairs: the kd walk");
                return;
            }
            if (!by_deposit) {
                photons_->launch(
                    csk::detail::PairParams{node_map(map, m), queries, {}, sink, first, 0}, n);
                return;
            }
            if (balls_first != first || balls_n != n) { // not a grown buffer's search again
                balls_n = 0;
                DeviceMemory boxes;
                boxes.allocate(device, n * sizeof(OptixAabb), OPTIX_AABB_BUFFER_BYTE_ALIGNMENT,
                               "cskPhotonMapFindPairs: the queries' boxes");
                check_cuda(csk::detail::query_boxes(queries, first, n,
                                                    static_cast<csk::detail::Box*>(boxes.get()), s),
                           "cskPhotonMapFindPairs: the queries' boxes");
                csk::detail::MapDesc d = map.desc();
                d.accel = CSK_GPU_ACCEL_GAS;
                d.compact = false; // a batch's
                balls.build(device, std::move(boxes), n, d);
                balls_first = first;
                balls_n = n;
            }
            // check_capacity keeps m.count within a GAS, under OptiX's 2^30 launch size
            by_deposit_->launch(
                csk::detail::PairParams{node_map(map, m), queries, {}, sink, first, balls.gas()},
                m.count);
        });
}

void CSKGpuPairsImpl::find(csk::detail::GpuBeamMap const& map, CSKGpuBeamQueries const& q,
                           CSKRangeFunction use, void* user) {
    check_any_hit(map.desc(), "cskBeamMapFindPairs");
    bool const walk = map.desc().accel == CSK_GPU_ACCEL_NONE;
    CSKBeamMapData const m = map.data();
    CSKPixelFootprint const& f = m.pixel_footprint;
    csk::detail::BeamFind const beams{map.pieces(),
                                      reinterpret_cast<csk::PhotonTime const*>(m.times),
                                      reinterpret_cast<unsigned char const*>(q.queries),
                                      map.gas(),
                                      {f.eye[0], f.eye[1], f.eye[2]},
                                      f.angle,
                                      q.stride ? q.stride : uint32_t{sizeof(CSKBeamQuery)}};
    batches("cskBeamMapFindPairs", q.count, m.count, walk ? nullptr : &beams_,
            csk::detail::Module::kBeamPairs, use, user,
            [&](uint32_t first, uint32_t n, csk::detail::PairSink const& sink) {
                if (walk) {
                    check_cuda(csk::detail::find_beam_pairs_kd(beams, map.tree(), map.n_pieces(),
                                                               first, n, sink,
                                                               stream(*device->gpu)),
                               "cskBeamMapFindPairs: the kd walk");
                    return;
                }
                beams_->launch(csk::detail::PairParams{{}, {}, beams, sink, first, 0}, n);
            });
}

CSK_API_NAMESPACE_END

CSK_NAMESPACE_BEGIN
namespace detail {

void GpuPhotonMap::pick(CSKGpuQueries const& q, CSKGpuPickDesc const& d,
                        CSKGuideImpl const* guide) const {
    Scope const scope(*device->gpu);
    check_any_hit(desc_, "cskPhotonMapPick");
    CSKPhotonMapData const m = data();
    // An empty map's picks, none, need no pipeline.
    bool const walk = desc_.accel == CSK_GPU_ACCEL_NONE || !m.count;
    if (!walk && policy_ == CSK_RADIUS_PER_QUERY) // no structure: its finds box the queries
        throw Failure(CSK_ERROR_UNSUPPORTED,
                      "cskPhotonMapPick: a PerQuery map picks under CSK_GPU_ACCEL_NONE");
    CSKGuideData const g = guide ? guide->data() : CSKGuideData{};
    // Credits are each deposit's at its own radius, which a PerQuery map's lack (csk::pick's seen).
    if (policy_ == CSK_RADIUS_PER_QUERY && d.credit && g.feedback_surface)
        throw Failure(CSK_ERROR_UNSUPPORTED, "cskPhotonMapPick: a PerQuery map takes no credits");
    auto const bytes = [](void const* p) { return static_cast<unsigned char const*>(p); };
    csk::detail::PickArrays const a{bytes(d.u),
                                    bytes(d.credit),
                                    static_cast<unsigned char*>(static_cast<void*>(d.index)),
                                    static_cast<unsigned char*>(static_cast<void*>(d.scale)),
                                    d.count,
                                    g.feedback_surface,
                                    g.n_feedback,
                                    d.guide_offset,
                                    d.u_stride ? d.u_stride : uint32_t{sizeof(float)},
                                    d.credit_stride ? d.credit_stride : uint32_t{sizeof(float)},
                                    d.index_stride ? d.index_stride : uint32_t{sizeof(uint32_t)},
                                    d.scale_stride ? d.scale_stride : uint32_t{sizeof(float)}};
    csk::detail::Energy const e{
        d.energy.offset,
        d.energy.channels,
        {d.energy.coeffs[0], d.energy.coeffs[1], d.energy.coeffs[2], d.energy.coeffs[3]}};
    auto const k = static_cast<csk::Kernel>(d.kernel);
    csk::detail::QueryArrays const queries = query_arrays(q);
    std::lock_guard<std::mutex> const lock(pick_mutex_);
    if (!walk && !pick_)
        pick_ = std::make_unique<csk::detail::Module>(device, csk::detail::Module::kPicks);
    auto const s = stream(*device->gpu);
    // An OptiX launch has at most 2^30 indices (Programming Guide, Limits).
    for (uint64_t first = 0; first < q.count;) {
        auto const f = static_cast<uint32_t>(first);
        auto const n =
            static_cast<uint32_t>((std::min)(uint64_t{q.count} - first, uint64_t{1} << 30));
        if (walk)
            check_cuda(csk::detail::pick_kd(csk::detail::view<unsigned char>(m), m.record_bytes,
                                            queries, a, e, k, f, n, s),
                       "cskPhotonMapPick: the kd walk");
        else
            pick_->launch(csk::detail::PickParams{node_map(*this, m), queries, a, e, k, f}, n);
        first += n;
    }
}

} // namespace detail
CSK_NAMESPACE_END
