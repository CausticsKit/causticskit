// Photon beams [Jar11 7.3, CK20 6.2] on the CPU: a BVH over the beams from Embree's builder
// (beam_bvh.h), and a gather that passes every beam a ray window meets to the host.
#include "beam_map.h"

#include <causticskit/beam.h>
#include <causticskit/causticskit.hpp> // detail::footprint
#include <causticskit/photon.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <embree4/rtcore.h>
#include <limits>
#include <mutex>
#include <string>
#include <utility>

#include "beam_bvh.h"
#include "beam_cut.h"
#include "fp_env.h"
#if CSK_TASKING_TBB || CSK_EMBREE_TBB
#include <tbb/parallel_for.h>
#include <tbb/task_group.h>
#endif

RTC_NAMESPACE_USE // for an Embree built with EMBREE_API_NAMESPACE

CSK_NAMESPACE_BEGIN
namespace detail {

static_assert(CSK_BUILD_QUALITY_LOW == int{RTC_BUILD_QUALITY_LOW} &&
                  CSK_BUILD_QUALITY_MEDIUM == int{RTC_BUILD_QUALITY_MEDIUM} &&
                  CSK_BUILD_QUALITY_HIGH == int{RTC_BUILD_QUALITY_HIGH},
              "CSKBuildQuality is Embree's");

namespace {

using csk::beam::Header;

constexpr uint32_t kBlock = 1024; // beams per cut task; affects scheduling only

Header const* beams_at(void const* p) {
    return static_cast<Header const*>(p);
}

CSKError code_of(RTCError e) {
    switch (e) {
    case RTC_ERROR_OUT_OF_MEMORY:
    case RTC_ERROR_CANCELLED:
        return CSK_ERROR_OUT_OF_MEMORY;
    case RTC_ERROR_INVALID_ARGUMENT:
        return CSK_ERROR_INVALID_ARGUMENT;
    case RTC_ERROR_UNSUPPORTED_CPU:
        return CSK_ERROR_UNSUPPORTED;
    default:
        return CSK_ERROR_UNKNOWN;
    }
}

} // namespace

struct CpuBeamMap::State {
    State(CSKDeviceImpl* d, CSKBeamMapDesc const& dd)
        : device(d), desc(dd), headers(d), records(d), times(d), pieces(d), prims(d) {}
    ~State() {
        clear();
        if (rtc)
            rtcReleaseDevice(rtc);
    }

    // Empties the map but keeps the storage of the beams and of the BVH for the next build.
    void empty() noexcept {
        root = 0;
        pieces.reset();
        prims.reset();
        headers.clear();
        records.clear();
        times.clear();
        n = record_bytes = 0;
        pixel_footprint = desc.pixel_footprint;
        footprint = csk::detail::footprint(pixel_footprint);
    }
    // Empties the map and frees its memory.
    void clear() noexcept {
        empty();
        if (bvh)
            rtcReleaseBVH(bvh);
        bvh = nullptr;
        headers.reset();
        records.reset();
        times.reset();
    }

    // Embree's memory monitor [Emb rtcSetDeviceMemoryMonitorFunction]. An allocation refused
    // after it happened (post) is still freed later, so its bytes are owed and frees pay them off.
    static bool monitor(void* user, ssize_t bytes, bool post) {
        State& s = *static_cast<State*>(user);
        if (bytes < 0) {
            int64_t const b = -static_cast<int64_t>(bytes);
            int64_t o = s.owed.load(std::memory_order_relaxed);
            while (o > 0 && !s.owed.compare_exchange_weak(o, o - std::min(o, b),
                                                          std::memory_order_relaxed)) {
            }
            s.device->release(b - std::clamp(o, int64_t{0}, b));
            return true;
        }
        try {
            s.device->reserve(bytes, "beam BVH");
            return true;
        } catch (Failure const& f) {
            s.note("", f.what());
        } catch (...) {
        }
        if (post)
            s.owed.fetch_add(bytes, std::memory_order_relaxed);
        return false;
    }
    static void on_error(void* user, RTCError, char const* message) {
        static_cast<State*>(user)->note("beam BVH: Embree: ", message ? message : "");
    }
    // Keeps the first reason given since take_note(), from any thread.
    void note(char const* prefix, char const* m) noexcept {
        std::lock_guard<std::mutex> lock(mutex);
        try {
            if (why.empty())
                why = std::string(prefix) + m;
        } catch (...) {
        }
    }
    std::string take_note() noexcept {
        std::lock_guard<std::mutex> lock(mutex);
        return std::exchange(why, std::string());
    }

    // end() throws what Embree reported since begin(): the error of this thread
    // [Emb rtcGetDeviceError], or an allocation that the budget refused on any thread.
    void begin() {
        rtcGetDeviceError(rtc); // drops a stale error of this thread, e.g. one a host never read
        take_note();
        refused.store(false, std::memory_order_relaxed);
    }
    void end() {
        RTCError e = rtcGetDeviceError(rtc);
        std::string const reason = take_note();
        if (e == RTC_ERROR_NONE && refused.load(std::memory_order_relaxed))
            e = RTC_ERROR_OUT_OF_MEMORY;
        if (e != RTC_ERROR_NONE)
            throw Failure(code_of(e),
                          reason.empty() ? "beam BVH: Embree error " + std::to_string(e) : reason);
    }

    // The callbacks of rtcBuildBVH, called on Embree's threads. An allocation that the budget
    // refuses returns null. Nothing is written through it, and end() fails the build.
    template <class T> T* alloc(RTCThreadLocalAllocator a) {
        auto* const p = static_cast<T*>(rtcThreadLocalAlloc(a, sizeof(T), alignof(T)));
        if (!p) {
            rtcGetDeviceError(rtc); // otherwise a host's device keeps the error on this thread
            refused.store(true, std::memory_order_relaxed);
        }
        return p;
    }
    static void* create_node(RTCThreadLocalAllocator a, unsigned, void* user) {
        auto* const node = static_cast<State*>(user)->alloc<BeamNode>(a);
        if (node)
            for (int c = 0; c < kBeamWide; ++c) {
                for (int axis = 0; axis < 3; ++axis) {
                    node->lo[axis][c] = std::numeric_limits<float>::infinity();
                    node->hi[axis][c] = -std::numeric_limits<float>::infinity();
                }
                node->child[c] = 0;
            }
        return node;
    }
    static void set_children(void* node, void** children, unsigned count, void*) {
        if (node)
            for (unsigned c = 0; c < count; ++c)
                static_cast<BeamNode*>(node)->child[c] = reinterpret_cast<uintptr_t>(children[c]);
    }
    static void set_bounds(void* node, RTCBounds const** b, unsigned count, void*) {
        if (auto* const n = static_cast<BeamNode*>(node))
            for (unsigned c = 0; c < count; ++c) {
                float const lo[3] = {b[c]->lower_x, b[c]->lower_y, b[c]->lower_z};
                float const hi[3] = {b[c]->upper_x, b[c]->upper_y, b[c]->upper_z};
                for (int axis = 0; axis < 3; ++axis) {
                    n->lo[axis][c] = lo[axis];
                    n->hi[axis][c] = hi[axis];
                }
            }
    }
    static void* create_leaf(RTCThreadLocalAllocator a, RTCBuildPrimitive const* prims,
                             size_t count, void* user) {
        State& s = *static_cast<State*>(user);
        auto* const leaf = s.alloc<BeamLeaf>(a);
        if (!leaf)
            return nullptr;
        csk::detail::FtzScope const ftz; // the FP mode of library tasks, on any Embree thread
        *leaf = {};
        leaf->n = static_cast<uint32_t>(count);
        for (size_t i = 0; i < count; ++i) {
            csk::beam::Piece const& p = s.pieces[prims[i].primID];
            Header const& b = beams_at(s.headers.data())[p.beam];
            float len; // v and len as beam::hit computes them
            Vec3f const v = beam_axis(b, len);
            for (int axis = 0; axis < 3; ++axis) {
                leaf->p0[axis][i] = b.p0[axis];
                leaf->dir[axis][i] = v[axis];
            }
            leaf->len[i] = len;
            leaf->radius[i] = b.radius;
            leaf->cone_slope[i] = b.cone_slope;
            leaf->s0[i] = p.s0;
            leaf->s1[i] = p.s1;
            leaf->index[i] = p.beam;
        }
        return reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(leaf) | 1u);
    }

    // Cuts the beams into pieces (beam_cut.h) and makes the builder's primitives from their boxes.
    // Returns the number of pieces.
    uint32_t cut_pieces() {
        Header const* const beams = beams_at(headers.data());
        csk::beam::PixelFootprint const& f = footprint;
        float const k = csk::detail::kCpuPieceWidths;
        uint32_t const blocks = n / kBlock + (n % kBlock != 0);
        csk::detail::Buffer<uint64_t> first(device);
        first.resize(size_t(n) + 1, "beam pieces");
        device->parallel_for(blocks, [&](uint32_t block) {
            uint32_t const i0 = block * kBlock, i1 = i0 + std::min(kBlock, n - i0);
            for (uint32_t i = i0; i != i1; ++i)
                first[i + 1] = csk::detail::cut(beams[i], f, k, i, [](csk::beam::Piece const&) {});
        });
        for (uint32_t i = 0; i < n; ++i)
            first[i + 1] += first[i];
        if (first[n] > UINT32_MAX) // RTCBuildPrimitive's primID
            throw Failure(CSK_ERROR_CAPACITY, "cskBeamMapBuild: more than 2^32 - 1 pieces");
        pieces.resize_for_overwrite(first[n], "beam pieces");
        prims.resize_for_overwrite(first[n], "beam BVH");
        device->parallel_for(blocks, [&](uint32_t block) {
            uint32_t const i0 = block * kBlock, i1 = i0 + std::min(kBlock, n - i0);
            for (uint32_t i = i0; i != i1; ++i) {
                uint32_t j = static_cast<uint32_t>(first[i]);
                float const pad = csk::detail::cut_pad(beams[i], f);
                csk::detail::cut(beams[i], f, k, i, [&](csk::beam::Piece const& p) {
                    auto const b = csk::detail::bounds(beams[i], f, p, pad);
                    pieces[j] = p;
                    prims[j] = {b.lo.x, b.lo.y, b.lo.z, 0u, b.hi.x, b.hi.y, b.hi.z, j};
                    ++j;
                });
            }
        });
        return static_cast<uint32_t>(first[n]);
    }

    // Builds the BVH over the boxes of the pieces [Emb rtcBuildBVH] at desc.build_quality, then
    // frees the pieces. Without a split callback, HIGH builds as MEDIUM. Runs on a library task.
    void build_bvh() {
        uint32_t const m = static_cast<uint32_t>(prims.size());
        begin();
        // Embree sizes a BVH's blocks at its first build (FastAllocator::init_estimate), so the
        // BVH is kept only for builds of no more pieces.
        if (bvh && m > bvh_pieces) {
            rtcReleaseBVH(bvh);
            bvh = nullptr;
        }
        if (!bvh) {
            bvh = rtcNewBVH(rtc);
            bvh_pieces = m;
        }
        RTCBuildArguments a = rtcDefaultBuildArguments();
        a.buildQuality = static_cast<RTCBuildQuality>(desc.build_quality);
        // Embree's own settings for leaves of M primitives (BVHNBuilderSAH), which fill a leaf.
        a.maxBranchingFactor = a.sahBlockSize = a.minLeafSize = a.maxLeafSize = kBeamWide;
        a.maxDepth = kBeamDepth;
        a.bvh = bvh;
        a.primitives = prims.data();
        a.primitiveCount = a.primitiveArrayCapacity = m;
        a.createNode = create_node;
        a.setNodeChildren = set_children;
        a.setNodeBounds = set_bounds;
        a.createLeaf = create_leaf;
        a.userPtr = this;
        // rtcBuildBVH does not set FTZ and DAZ for its tasks. The context passes this task's FP
        // mode (FtzScope) to them; it is bound, so the caller's cancellation still reaches it.
        // Without FTZ the SAH build is much slower on many threads.
        void* built = nullptr;
#if CSK_TASKING_TBB || CSK_EMBREE_TBB
        tbb::task_group_context mode(tbb::task_group_context::bound,
                                     tbb::task_group_context::default_traits |
                                         tbb::task_group_context::fp_settings);
        if (bvh)
            tbb::parallel_for(0, 1, [&](int) { built = rtcBuildBVH(&a); }, mode);
#else
        if (bvh)
            built = rtcBuildBVH(&a);
#endif
        end();
        if (!built)
            throw Failure(CSK_ERROR_UNKNOWN, "beam BVH: no tree built");
        root = reinterpret_cast<uintptr_t>(built);
        pieces.reset();
        prims.reset();
    }

    // Cuts the n > 0 beams held, builds their BVH and adds the build's stats, timed from start.
    void index(std::chrono::steady_clock::time_point start) {
        uint32_t const cut = cut_pieces();
        device->parallel_for(1, [&](uint32_t) { build_bvh(); });
        std::chrono::duration<double> const seconds = std::chrono::steady_clock::now() - start;
        device->add_stat("beam_map.build_seconds", seconds.count());
        device->add_stat("beam_map.beams", n);
        device->add_stat("beam_map.pieces", cut);
    }

    CSKDeviceImpl* const device;
    CSKBeamMapDesc const desc;
    // From the desc, or from a GPU map's download while the map holds one
    CSKPixelFootprint pixel_footprint = desc.pixel_footprint;
    csk::beam::PixelFootprint footprint = csk::detail::footprint(pixel_footprint);
    RTCDevice rtc = nullptr;
    RTCBVH bvh = nullptr;
    uint32_t bvh_pieces = 0; // the piece count of bvh's first build
    uintptr_t root = 0;      // the root of bvh: a BeamNode or BeamLeaf (beam_bvh.h)
    // The widest gather the CPU runs: the x86-64-v3 object, unless the baseline has eight lanes.
    csk::detail::GatherBeams* const gather =
#if CSK_ISA_V3 && !defined(__AVX__)
        device->isa_level >= 3 ? csk::detail::v3::gather_beams :
#endif
                               csk::detail::gather_beams;
    csk::detail::GatherPointBeams* const gather_point =
#if CSK_ISA_V3 && !defined(__AVX__)
        device->isa_level >= 3 ? csk::detail::v3::gather_point_beams :
#endif
                               csk::detail::gather_point_beams;
    csk::detail::Buffer<uint8_t> headers, records;
    csk::detail::Buffer<csk::PhotonTime> times;
    // Held by a build until its BVH is built.
    csk::detail::OverwriteBuffer<csk::beam::Piece> pieces;
    csk::detail::OverwriteBuffer<RTCBuildPrimitive> prims;
    uint32_t n = 0, record_bytes = 0, generation = 0;
    std::atomic<int64_t> owed{0};
    std::atomic<bool> refused{false};
    std::mutex mutex;
    std::string why;
};

CpuBeamMap::CpuBeamMap(CSKDeviceImpl* d, CSKBeamMapDesc const& desc)
    : CSKBeamMapImpl(d), s_(std::make_unique<State>(d, desc)) {
    State& s = *s_;
    if (desc.rtc_device) {
        s.rtc = static_cast<RTCDevice>(desc.rtc_device);
        rtcRetainDevice(s.rtc);
        return;
    }
    // The library's own device, whose memory monitor counts the BVH against the budget. Embree
    // runs on the most threads any of its devices asks for (Device::initTaskingSystem), and this
    // one asks for all, so a host's "threads=N" has no effect while the map lives.
    s.rtc = rtcNewDevice(nullptr);
    if (!s.rtc)
        throw Failure(code_of(rtcGetDeviceError(nullptr)), "beam BVH: rtcNewDevice failed");
    rtcSetDeviceMemoryMonitorFunction(s.rtc, State::monitor, &s);
    rtcSetDeviceErrorFunction(s.rtc, State::on_error, &s);
}

CpuBeamMap::~CpuBeamMap() = default;

void CpuBeamMap::clear() noexcept {
    s_->generation = csk::detail::next_generation();
    s_->clear();
}

void CpuBeamMap::build(CSKBeamDepositsImpl* store) {
    State& s = *s_;
    s.generation = csk::detail::next_generation();
    s.empty();
    check_store(*this, store, "cskBeamMapBuild");
    Pass& pass = static_cast<CpuStore<CSKBeamDepositsImpl>&>(*store).p;
    auto const start = std::chrono::steady_clock::now();
    try {
        {
            Pass::Taken const taken = pass.take();
            taken.join(s.headers, s.records, s.times);
            s.n = taken.n;
        }
        s.record_bytes = pass.desc.record_bytes;
        if (s.n == 0)
            return;
        // Embree's builder does not check the boxes, so valid_beam does. csk_reserved belongs to
        // the build and is zeroed, so a value that a C host left unset never reaches the map.
        auto* const beams = static_cast<Header*>(static_cast<void*>(s.headers.data()));
        for (uint32_t i = 0; i < s.n; ++i) {
            beams[i].csk_reserved = 0;
            if (!csk::detail::valid_beam(beams[i], s.footprint))
                throw Failure(CSK_ERROR_INVALID_ARGUMENT,
                              "cskBeamMapBuild: beam " + std::to_string(i) +
                                  ": radius or cone_slope < 0 or NaN, an end not finite, or its "
                                  "box past 1.844e18");
        }
        s.index(start);
    } catch (...) {
        s.clear();
        throw;
    }
}

CpuBeamMap::Arrays CpuBeamMap::receive(uint32_t n, uint32_t record_bytes, bool timed) {
    clear();
    State& s = *s_;
    s.headers.resize(std::size_t{n} * sizeof(Header), "beam map: beams");
    s.records.resize(std::size_t{n} * record_bytes, "beam map: records");
    s.times.resize(timed ? n : 0, "beam map: times");
    s.n = n;
    s.record_bytes = record_bytes;
    return {s.headers.data(), s.records.data(), timed ? s.times.data() : nullptr};
}

void CpuBeamMap::take(CSKPixelFootprint const& f, uint32_t generation) {
    State& s = *s_;
    s.pixel_footprint = f;
    s.footprint = csk::detail::footprint(f);
    if (s.n)
        s.index(std::chrono::steady_clock::now());
    s.generation = generation;
}

CSKBeamMapData CpuBeamMap::data() const {
    State const& s = *s_;
    return {s.headers.empty()
                ? nullptr
                : static_cast<CSKBeamHeader const*>(static_cast<void const*>(s.headers.data())),
            s.records.empty() ? nullptr : s.records.data(),
            s.times.empty()
                ? nullptr
                : static_cast<CSKPhotonTime const*>(static_cast<void const*>(s.times.data())),
            s.n,
            s.record_bytes,
            s.generation,
            0,
            nullptr,
            s.pixel_footprint,
            false};
}

void CpuBeamMap::gather(CSKBeamQuery const& q, CSKBeamVisitFunction visit, void* user) const {
    csk::beam::Query const b{{q.origin[0], q.origin[1], q.origin[2]},
                             {q.dir[0], q.dir[1], q.dir[2]},
                             q.t_near,
                             q.t_far,
                             q.u_width,
                             q.w_pixel,
                             q.time};
    // The limit also keeps the reciprocal of dir above 0 under FTZ, as the slab test needs.
    if (!csk::beam::valid(b))
        throw Failure(CSK_ERROR_INVALID_ARGUMENT, "cskBeamMapGather: t_near or t_far < 0 or NaN, "
                                                  "or an origin or dir past 1.844e18 or NaN");
    if (!s_->root)
        return;
    s_->gather(s_->root, s_->footprint, b, s_->times.empty() ? nullptr : s_->times.data(), visit,
               user);
}

// No validity test: a point has no reciprocal to guard, and a non-finite point is in no box.
void CpuBeamMap::gather(CSKPointQuery const& q, CSKBeamPointVisitFunction visit, void* user) const {
    if (!s_->root)
        return;
    csk::Query p;
    p.x = {q.x[0], q.x[1], q.x[2]};
    p.r = q.r;
    p.time = q.time;
    s_->gather_point(s_->root, s_->footprint, p, s_->times.empty() ? nullptr : s_->times.data(),
                     visit, user);
}

} // namespace detail
CSK_NAMESPACE_END
