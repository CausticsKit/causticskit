// The GPU finds and pick. A find appends every pair that the matching CPU gather visits to a
// buffer that the host's kernels read. cskPhotonMapPick is csk::pick per query [CK20 6.1]. Each
// runs as a walk of the map's tree or in the library's OptiX module.
#include "gpu_pairs.h"

#include <causticskit/causticskit.hpp> // detail::view

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstddef>
#include <cuda_runtime_api.h>
#include <limits>
#include <string>
#include <type_traits>

#include "beam_cut.h"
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

// The cap of a window find (BeamFind::cap), in tests of 16-width pieces: the share of one thread
// slot in a launch of 256 tests per window. A longer chain of tests in one window would set the
// time of the launch (Brent 1974, The Parallel Evaluation of General Arithmetic Expressions). No
// source for 256; tested faster than no cap and, on average, than any fixed cap of 64 to 512.
constexpr double kWindowTests = 256.0;

static_assert(sizeof(CSKBeamQuery) == 11 * sizeof(float) && offsetof(CSKBeamQuery, dir) == 12 &&
                  offsetof(CSKBeamQuery, t_near) == 24 && offsetof(CSKBeamQuery, time) == 40,
              "BeamFind::query's eleven floats");
static_assert(sizeof(CSKRayQuery) == 11 * sizeof(float) && offsetof(CSKRayQuery, t0) == 24 &&
                  offsetof(CSKRayQuery, time) == 40,
              "RayArrays' eleven floats");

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

csk::detail::RawPhotons raw_photons(csk::detail::GpuPhotonMap const& map,
                                    CSKPhotonMapData const& m) {
    auto const pitch = static_cast<uint32_t>(map.pitch());
    return {static_cast<unsigned char const*>(m.photons),
            reinterpret_cast<csk::PhotonTime const*>(m.times),
            map.gas(),
            m.count,
            pitch,
            pitch - static_cast<uint32_t>(sizeof(csk::PhotonHeader))};
}

// Throws unless the map calls the any-hit program exactly once per primitive, as a find needs
// (optix_programs.h).
void check_any_hit(csk::detail::MapDesc const& d, char const* what) {
    if (d.accel != CSK_GPU_ACCEL_NONE &&
        ((d.geometry_flags & OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT) ||
         !(d.geometry_flags & OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL)))
        throw Failure(CSK_ERROR_UNSUPPORTED,
                      std::string(what) + ": a map whose geometry flags skip its any-hit or may "
                                          "call it twice");
}

// Replaces `m` (`held` units of `unit` bytes) by a buffer of at least `need` units and returns
// its units. The size doubles, up to `most`, if the device has the memory. The old buffer is
// freed only once the new one exists: after a refusal, the halved batch still uses it.
uint64_t regrow(CSKDeviceImpl* device, DeviceMemory& m, uint64_t held, uint64_t need, uint64_t most,
                std::size_t unit, char const* what) {
    uint64_t const doubled = (std::min)((std::max)(need, 2 * held), most);
    DeviceMemory bigger;
    uint64_t size = doubled;
    try {
        bigger.allocate(device, size * unit, csk::detail::kStoreAlign, what);
    } catch (Failure const& f) {
        if (doubled == need || f.code != CSK_ERROR_OUT_OF_MEMORY)
            throw;
        size = need;
        bigger.allocate(device, size * unit, csk::detail::kStoreAlign, what);
    }
    m = std::move(bigger);
    return size;
}

} // namespace

CSKGpuPairsImpl::CSKGpuPairsImpl(CSKDeviceImpl* d, uint32_t capacity) : Object(d) {
    csk::detail::Scope const s(*d->gpu);
    counter_.allocate(device, 4 * sizeof(unsigned long long), sizeof(unsigned long long),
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
    capacity_ = regrow(device, pairs_, capacity_, n, kMost, kPairBytes, "GPU pairs");
}

template <class Launch>
void CSKGpuPairsImpl::batches(char const* what, uint64_t count, uint32_t items,
                              std::unique_ptr<csk::detail::Module>* pipeline,
                              csk::detail::Module::Layout const& layout, CSKRangeFunction use,
                              void* user, Launch&& launch, uint32_t hits) {
    count_ = 0;
    // Before run_passes: a refused pipeline is no reason to halve the batch.
    if (pipeline && items) {
        if (!*pipeline)
            *pipeline = std::make_unique<csk::detail::Module>(device, layout);
        (*pipeline)->hit_records(hits);
    }

    // Finds the pairs of queries [first, last), and again after growing a buffer too small.
    auto const search = [&](uint64_t first, uint64_t last) {
        // `use` may have changed the context or left a CUDA error, which stays with the host.
        csk::detail::Scope const back(*device->gpu);
        auto const s = stream(*device->gpu);
        auto* const counter = static_cast<unsigned long long*>(counter_.get());
        unsigned long long found = 0;
        try {
            for (;;) {
                if (items) {
                    check_cuda(cudaMemsetAsync(counter, 0, counter_.bytes(), s), "cudaMemsetAsync");
                    auto const a = static_cast<uint32_t>(first),
                               n = static_cast<uint32_t>(last - first);
                    csk::detail::PairSink const sink{static_cast<uint32_t*>(pairs_.get()), counter,
                                                     capacity_};
                    // a launch that reads the count back returns it
                    if constexpr (std::is_void_v<decltype(launch(a, n, sink))>) {
                        launch(a, n, sink);
                        csk::detail::read_back(device, &found, counter, sizeof(found));
                    } else
                        found = launch(a, n, sink);
                }
                if (found <= capacity_)
                    break;
                grow(found, what);
            }
        } catch (...) {
            csk::detail::drain(device);
            throw;
        }
        count_ = static_cast<uint32_t>(found);
    };
    // run_passes retries a search that ran out of room over the first half of the batch.
    uint64_t first = 0, last = 0;
    std::atomic<bool> retrying{false}; // no trace function reads it here
    // An OptiX launch has at most 2^30 indices (OptiX Programming Guide, Limits).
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
        count_ = 0;
        throw;
    }
}

void CSKGpuPairsImpl::find(csk::detail::GpuPhotonMap const& map, CSKGpuQueries const& q,
                           CSKRangeFunction use, void* user) {
    char const* const what = "cskPhotonMapFindPairs";
    check_any_hit(map.desc(), what);
    bool const walk = map.desc().accel == CSK_GPU_ACCEL_NONE;
    // PerQuery: the queries carry the radius, so the balls of each batch of queries are boxed
    // and the deposits are traced against them.
    bool const by_deposit = !walk && map.policy() == CSK_RADIUS_PER_QUERY;
    CSKPhotonMapData const m = map.data();
    csk::detail::QueryArrays const queries = query_arrays(q);
    csk::detail::BoxAccel balls;
    uint32_t balls_first = 0, balls_n = 0;
    // The queries of a Deposited map are photons in light-path order (the visible-points style).
    // The walk takes a batch of 2^17 or more in the Morton order of their positions; RTNN
    // reorders its queries too [Zhu22 4]. No source for 2^17: tested faster than unsorted from
    // that size, slower below it and for the OptiX find.
    constexpr uint32_t kSortFrom = 1u << 17;
    bool const sort = walk && map.policy() == CSK_RADIUS_DEPOSITED;
    uint32_t const* sorted = nullptr;
    uint32_t sorted_first = 0, sorted_n = 0;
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
            bool const sorts = sort && n >= kSortFrom && n <= INT_MAX; // CUB's count is an int
            if (sorts && (sorted_first != first || sorted_n != n)) {   // not after a grown buffer
                sorted_n = 0;
                std::size_t bytes = 0;
                check_cuda(csk::detail::morton_order_bytes(n, bytes),
                           "cskPhotonMapFindPairs: the queries' order");
                if (order_.bytes() < bytes)
                    regrow(device, order_, order_.bytes(), bytes, UINT64_MAX, 1,
                           "cskPhotonMapFindPairs: the queries' order");
                ordered_ = {};
                check_cuda(csk::detail::morton_order(queries, first, n, order_.get(), sorted, s),
                           "cskPhotonMapFindPairs: the queries' order");
                sorted_first = first;
                sorted_n = n;
            }
            if (walk) {
                check_cuda(csk::detail::find_pairs_walk(csk::detail::view<unsigned char>(m),
                                                        queries, first, sorts ? sorted : nullptr, n,
                                                        sink, s),
                           "cskPhotonMapFindPairs: the walk");
                return;
            }
            if (!by_deposit) {
                photons_->launch(
                    csk::detail::PairParams{raw_photons(map, m), queries, {}, sink, first, 0, {}},
                    n);
                return;
            }
            if (balls_first != first || balls_n != n) { // not after a grown buffer
                balls_n = 0;
                DeviceMemory boxes;
                boxes.allocate(device, n * sizeof(OptixAabb), OPTIX_AABB_BUFFER_BYTE_ALIGNMENT,
                               "cskPhotonMapFindPairs: the queries' boxes");
                check_cuda(csk::detail::query_boxes(queries, first, n,
                                                    static_cast<csk::detail::Box*>(boxes.get()), s),
                           "cskPhotonMapFindPairs: the queries' boxes");
                csk::detail::MapDesc d = map.desc();
                d.accel = CSK_GPU_ACCEL_GAS;
                d.compact = false; // the GAS lasts one batch
                balls.build(device, std::move(boxes), n, d);
                balls_first = first;
                balls_n = n;
            }
            // check_capacity keeps m.count within a GAS, which is under OptiX's launch limit
            by_deposit_->launch(
                csk::detail::PairParams{
                    raw_photons(map, m), queries, {}, sink, first, balls.gas(), {}},
                m.count);
        });
}

void CSKGpuPairsImpl::find(csk::detail::GpuBeamMap const& map, CSKGpuBeamQueries const& q,
                           CSKRangeFunction use, void* user) {
    char const* const what = "cskBeamMapFindPairs";
    check_any_hit(map.desc(), what);
    bool const walk = map.desc().accel == CSK_GPU_ACCEL_NONE;
    CSKBeamMapData const m = map.data();
    CSKPixelFootprint const& f = m.pixel_footprint;
    // The first search tests the pieces of the map against each window as cskBeamMapGather does,
    // up to the cap. A window that would test more (through the focus of a caustic) is marked, and
    // its pairs are dropped. The second search runs from the beams, by the alternative of
    // [Eva21 3.2]: each map piece walks a tree over the marked windows, which are cut like a beam
    // as wide as the widest beam. The walk is a kernel, not an OptiX launch: no source; tested no
    // slower.
    csk::detail::BeamFind beams{map.pieces(),
                                reinterpret_cast<csk::PhotonTime const*>(m.times),
                                reinterpret_cast<unsigned char const*>(q.queries),
                                m.instanced ? m.handle : map.gas(),
                                {f.eye[0], f.eye[1], f.eye[2]},
                                f.angle,
                                f.width,
                                q.stride ? q.stride : uint32_t{sizeof(CSKBeamQuery)},
                                0,
                                nullptr,
                                nullptr};
    auto const s = stream(*device->gpu);
    int const gpu = device->gpu->desc.cuda_device;
    int sms = 0, per_sm = 0;
    check_cuda(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, gpu),
               "cudaDeviceGetAttribute");
    check_cuda(cudaDeviceGetAttribute(&per_sm, cudaDevAttrMaxThreadsPerMultiProcessor, gpu),
               "cudaDeviceGetAttribute");
    double const slots = static_cast<double>(sms) * per_sm,
                 tests = kWindowTests * static_cast<double>(csk::detail::kInstancePieceWidths /
                                                            map.piece_widths());
    std::string const at = std::string(what) + ": the windows past the cap";
    auto const fit = [&](DeviceMemory& d, std::size_t bytes) {
        if (d.bytes() < bytes)
            regrow(device, d, d.bytes(), bytes, UINT64_MAX, 1, at.c_str());
    };
    DeviceMemory nodes, sorted; // the tree over the window pieces, and the pieces in its order
    batches(
        what, q.count, m.count, walk ? nullptr : &beams_, csk::detail::Module::kBeamPairs, use,
        user,
        [&](uint32_t first, uint32_t n, csk::detail::PairSink const& sink) -> unsigned long long {
            fit(marked_, n * sizeof(uint32_t));
            beams.marked = static_cast<uint32_t*>(marked_.get());
            unsigned long long got[4]; // the four words of sink.count (mark)
            beams.cap = static_cast<uint32_t>(tests * n / slots);
            check_cuda(cudaMemsetAsync(beams.marked, 0, n * sizeof(uint32_t), s),
                       "cudaMemsetAsync");
            if (walk)
                check_cuda(csk::detail::find_beam_pairs_walk(beams, map.tree(), first, n, sink, s),
                           "cskBeamMapFindPairs: the walk");
            else
                beams_->launch(csk::detail::PairParams{{}, {}, beams, sink, first, 0, {}}, n);
            csk::detail::read_back(device, got, sink.count, sizeof(got));
            unsigned long long const found = got[0], from = ~got[2], to = got[3];
            if (!got[1] || found > sink.capacity) // no marks, or the buffer grows first
                return found;
            // CUB's counts are ints; run_passes halves the batch
            if (n >= INT_MAX || to - from > INT_MAX)
                throw Failure(CSK_ERROR_CAPACITY, at + ": 2^31 - 1 windows or pairs or more");
            if (reached_ != m.generation) {
                reached_ = 0;
                fit(reach_, sizeof(csk::detail::BeamReach));
                auto* const x = static_cast<csk::detail::BeamReach*>(reach_.get());
                check_cuda(cudaMemsetAsync(x, 0, sizeof(*x), s), "cudaMemsetAsync");
                check_cuda(cudaMemsetAsync(x->box, 0xFF, sizeof(x->box), s), "cudaMemsetAsync");
                check_cuda(
                    csk::detail::beam_reach(m.headers, m.count, csk::detail::footprint(f), x, s),
                    at.c_str());
                reached_ = m.generation;
            }
            auto const* const r = static_cast<csk::detail::BeamReach const*>(reach_.get());
            auto const span = static_cast<uint32_t>(to - from);
            std::size_t scan = 0, drop = 0;
            check_cuda(csk::detail::piece_offsets(nullptr, scan, nullptr, nullptr, n + 1, nullptr),
                       at.c_str());
            check_cuda(csk::detail::drop_marked(nullptr, drop, nullptr, first, nullptr, span,
                                                nullptr, nullptr),
                       at.c_str());
            // The piece counts and offsets of the windows, the pairs kept, and CUB's scratch.
            std::size_t const words = 2 * (std::size_t{n} + 1) + 1;
            fit(cut_, words * sizeof(uint64_t) + (std::max)(scan, drop));
            auto* const c = static_cast<uint64_t*>(cut_.get());
            uint64_t* const o = c + n + 1;
            void* const scratch = c + words;
            check_cuda(cudaMemsetAsync(o + n + 1, 0, sizeof(uint64_t), s), "cudaMemsetAsync");
            if (span)
                check_cuda(csk::detail::drop_marked(scratch, drop, beams.marked, first,
                                                    sink.pairs + 2 * from, span, o + n + 1, s),
                           at.c_str());
            check_cuda(cudaMemsetAsync(c + n, 0, sizeof(uint64_t), s), "cudaMemsetAsync");
            check_cuda(csk::detail::window_count(beams, r, first, n, c, s), at.c_str());
            check_cuda(csk::detail::piece_offsets(scratch, scan, c, o, n + 1, s), at.c_str());
            uint64_t sums[2]; // the pieces of all windows, and the pairs kept in the stretch
            csk::detail::read_back(device, sums, o + n, sizeof(sums));
            uint64_t const total = sums[0], gap = span - sums[1], rest = found - gap,
                           moved = (std::min)(gap, uint64_t{found - to});
            if (moved) // moves the last pairs into the gap the dropped pairs left in the stretch
                check_cuda(cudaMemcpyAsync(sink.pairs + 2 * (to - gap),
                                           sink.pairs + 2 * (found - moved), moved * kPairBytes,
                                           cudaMemcpyDeviceToDevice, s),
                           "cudaMemcpyAsync");
            if (total > csk::detail::kMaxItems)
                throw Failure(CSK_ERROR_CAPACITY, at + ": too many pieces");
            if (!total)
                return rest;
            fit(windows_, total * sizeof(csk::beam::Piece));
            fit(boxes_, total * sizeof(csk::detail::Box));
            auto* const box = static_cast<csk::detail::Box*>(boxes_.get());
            check_cuda(csk::detail::window_write(beams, r, first, n, o,
                                                 static_cast<csk::beam::Piece*>(windows_.get()),
                                                 box, s),
                       at.c_str());
            csk::PhotonBox const root =
                csk::detail::box_tree(device, box, static_cast<uint32_t>(total), windows_.get(),
                                      sorted, sizeof(csk::beam::Piece), nodes, at);
            beams.windows = static_cast<csk::beam::Piece const*>(sorted.get());
            // The pieces of the map walk in Morton order, so that neighbouring threads walk alike.
            // The sort waits for the second such search of the map, since it may take longer than
            // one search, and is skipped without the memory. A NONE map is already in tree order.
            uint32_t const n_pieces = map.n_pieces();
            if (ordered_.generation != m.generation || ordered_.n != n_pieces)
                ordered_ = {m.generation, n_pieces, nullptr};
            else if (!walk && !ordered_.index) {
                std::size_t bytes = 0;
                check_cuda(csk::detail::morton_order_bytes(n_pieces, bytes), at.c_str());
                try {
                    fit(order_, bytes);
                    uint32_t const* index = nullptr;
                    check_cuda(
                        csk::detail::morton_order(map.pieces(), n_pieces, order_.get(), index, s),
                        at.c_str());
                    ordered_.index = index;
                } catch (Failure const& x) {
                    if (x.code != CSK_ERROR_OUT_OF_MEMORY)
                        throw;
                }
            }
            check_cuda(cudaMemsetAsync(sink.count, 0, sizeof(*sink.count), s), "cudaMemsetAsync");
            check_cuda(csk::detail::find_window_pairs_walk(
                           beams, walk ? nullptr : ordered_.index, n_pieces,
                           {static_cast<csk::PhotonNode const*>(nodes.get()), root},
                           {sink.pairs + 2 * rest, sink.count, sink.capacity - rest}, s),
                       at.c_str());
            csk::detail::read_back(device, got, sink.count, sizeof(*got));
            return rest + got[0];
        },
        // the instances of an instanced map carry the desc's SBT offset
        m.instanced ? map.desc().sbt_offset + 1 : 1);
}

void CSKGpuPairsImpl::find(csk::detail::GpuBeamMap const& map, CSKGpuQueries const& q,
                           CSKRangeFunction use, void* user) {
    check_any_hit(map.desc(), "cskBeamMapFindPointPairs");
    bool const walk = map.desc().accel == CSK_GPU_ACCEL_NONE;
    CSKBeamMapData const m = map.data();
    CSKPixelFootprint const& f = m.pixel_footprint;
    csk::detail::BeamFind const beams{map.pieces(),
                                      reinterpret_cast<csk::PhotonTime const*>(m.times),
                                      nullptr,
                                      m.instanced ? m.handle : map.gas(),
                                      {f.eye[0], f.eye[1], f.eye[2]},
                                      f.angle,
                                      f.width,
                                      0,
                                      0,
                                      nullptr,
                                      nullptr};
    csk::detail::QueryArrays const queries = query_arrays(q);
    batches(
        "cskBeamMapFindPointPairs", q.count, m.count, walk ? nullptr : &beam_points_,
        csk::detail::Module::kBeamPointPairs, use, user,
        [&](uint32_t first, uint32_t n, csk::detail::PairSink const& sink) {
            if (walk) {
                check_cuda(csk::detail::find_beam_point_pairs_walk(
                               beams, queries, map.tree(), first, n, sink, stream(*device->gpu)),
                           "cskBeamMapFindPointPairs: the walk");
                return;
            }
            beam_points_->launch(csk::detail::PairParams{{}, queries, beams, sink, first, 0, {}},
                                 n);
        },
        m.instanced ? map.desc().sbt_offset + 1 : 1); // as in the window find
}

void CSKGpuPairsImpl::find(csk::detail::GpuPhotonMap const& map, CSKGpuRayQueries const& q,
                           CSKRangeFunction use, void* user) {
    char const* const what = "cskPhotonMapFindRayPairs";
    check_any_hit(map.desc(), what);
    bool const walk = map.desc().accel == CSK_GPU_ACCEL_NONE;
    if (!walk && map.policy() == CSK_RADIUS_PER_QUERY)
        throw Failure(CSK_ERROR_UNSUPPORTED,
                      std::string(what) + ": a PerQuery map with an IAS or GAS");
    CSKPhotonMapData const m = map.data();
    csk::detail::RayArrays const rays{reinterpret_cast<unsigned char const*>(q.queries),
                                      q.stride ? q.stride : uint32_t{sizeof(CSKRayQuery)}};
    batches(what, q.count, m.count, walk ? nullptr : &rays_, csk::detail::Module::kRayPairs, use,
            user, [&](uint32_t first, uint32_t n, csk::detail::PairSink const& sink) {
                if (walk) {
                    check_cuda(csk::detail::find_ray_pairs_walk(csk::detail::view<unsigned char>(m),
                                                                rays, first, n, sink,
                                                                stream(*device->gpu)),
                               "cskPhotonMapFindRayPairs: the walk");
                    return;
                }
                rays_->launch(
                    csk::detail::PairParams{raw_photons(map, m), {}, {}, sink, first, 0, rays}, n);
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
    // An empty map picks nothing and needs no pipeline.
    bool const walk = desc_.accel == CSK_GPU_ACCEL_NONE || !m.count;
    if (!walk && data_.policy == CSK_RADIUS_PER_QUERY) // no structure: its finds box the queries
        throw Failure(CSK_ERROR_UNSUPPORTED,
                      "cskPhotonMapPick: a PerQuery map picks under CSK_GPU_ACCEL_NONE");
    CSKGuideData const g = guide ? guide->data() : CSKGuideData{};
    // A credit uses the radius of the deposit, which a PerQuery map lacks (seen of csk::pick).
    if (data_.policy == CSK_RADIUS_PER_QUERY && d.credit && g.feedback_surface)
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
    // At most 2^30 indices per OptiX launch.
    for (uint64_t first = 0; first < q.count;) {
        auto const f = static_cast<uint32_t>(first);
        auto const n =
            static_cast<uint32_t>((std::min)(uint64_t{q.count} - first, uint64_t{1} << 30));
        if (walk)
            check_cuda(csk::detail::pick_walk(csk::detail::view<unsigned char>(m), m.record_bytes,
                                              queries, a, e, k, f, n, s),
                       "cskPhotonMapPick: the walk");
        else
            pick_->launch(csk::detail::PickParams{raw_photons(*this, m), queries, a, e, k, f}, n);
        first += n;
    }
}

} // namespace detail
CSK_NAMESPACE_END
