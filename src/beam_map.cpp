// Photon beams on the CPU (mr-sanders photon_beams.cpp): an Embree 4 user-geometry BVH over
// the segments, a timed pass's widths by point queries, and a gather that hands every beam
// a window meets to the host.
#include "beam_map.h"

#include <opencaustics/beam.h>
#include <opencaustics/photon.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <embree4/rtcore.h>
#include <exception>
#include <mutex>
#include <string>
#include <utility>

RTC_NAMESPACE_USE // an Embree built with EMBREE_API_NAMESPACE

OC_API_NAMESPACE_BEGIN

namespace {

using oc::Vec3f;
using oc::beam::Header;
using oc::detail::Failure;

constexpr uint32_t kBlock = 1024; // beams a time-width task takes; scheduling only

Header const* beams_at(void const* p) {
    return static_cast<Header const*>(p);
}

OCError code_of(RTCError e) {
    switch (e) {
    case RTC_ERROR_OUT_OF_MEMORY:
    case RTC_ERROR_CANCELLED:
        return OC_ERROR_OUT_OF_MEMORY;
    case RTC_ERROR_INVALID_ARGUMENT:
        return OC_ERROR_INVALID_ARGUMENT;
    case RTC_ERROR_UNSUPPORTED_CPU:
        return OC_ERROR_UNSUPPORTED;
    default:
        return OC_ERROR_UNKNOWN;
    }
}

// What a gather's intersect callback reads, and what the host's visit threw.
struct GatherContext {
    RTCRayQueryContext base;
    oc::beam::Query q;
    oc::PhotonTime const* times = nullptr; // a timed pass's
    OCBeamVisitFunction visit = nullptr;
    void* user = nullptr;
    std::exception_ptr error;
};

struct Box {
    Vec3f lo, hi;
};

// MRS beam_gather.h beam_bounds: the box a beam's kernel reaches.
Box beam_bounds(Header const& b) {
    Vec3f const r{b.radius, b.radius, b.radius};
    return {min(b.p0, b.p1) - r, max(b.p0, b.p1) + r};
}

// MRS beam_bounds_cb.
void beam_bounds_cb(RTCBoundsFunctionArguments const* args) {
    Box const b = beam_bounds(beams_at(args->geometryUserPtr)[args->primID]);
    args->bounds_o->lower_x = b.lo.x;
    args->bounds_o->lower_y = b.lo.y;
    args->bounds_o->lower_z = b.lo.z;
    args->bounds_o->upper_x = b.hi.x;
    args->bounds_o->upper_y = b.hi.y;
    args->bounds_o->upper_z = b.hi.z;
}

// MRS beam_intersect_cb: the host gets every beam the ray passes, a timed pass's weighed
// by its time kernel. None reports a hit, so traversal visits them all; rtcIntersect1
// hands the callback one lane. Embree would swallow what visit throws, so it is kept for
// gather() and the rest of the traversal visits nothing.
void beam_intersect_cb(RTCIntersectFunctionNArguments const* args) {
    auto* ctx = reinterpret_cast<GatherContext*>(args->context);
    if (args->valid[0] == 0 || ctx->error)
        return;
    Header const& b = beams_at(args->geometryUserPtr)[args->primID];
    float kt = 1.0f;
    if (ctx->times) {
        kt = oc::time_kernel(ctx->times + args->primID, ctx->q.time);
        if (!(kt > 0.0f))
            return;
    }
    oc::beam::Hit h{};
    if (!oc::beam::hit(b, ctx->q, h))
        return;
    OCBeamHit const out{{h.dir.x, h.dir.y, h.dir.z}, h.s, h.tc, h.d_cam, h.k, h.sin_theta};
    try {
        ctx->visit(ctx->user, args->primID, &out, kt);
    } catch (...) {
        ctx->error = std::current_exception();
    }
}

// MRS: the M timed beams of other photons nearest a point, by their distance from it.
struct BeamNeighbours {
    struct Near {
        float d2, t;
    };
    Header const* beams;
    oc::PhotonTime const* times;
    uint8_t const* timed;
    Vec3f at;
    float time; // the asking beam's photon's, which its own chunks share
    Near* near; // M of them
    int M;
    int k = 0;
};

// MRS beam_neighbour_cb.
bool beam_neighbour_cb(RTCPointQueryFunctionArguments* args) {
    auto& n = *static_cast<BeamNeighbours*>(args->userPtr);
    Header const& b = n.beams[args->primID];
    float const t = n.times[args->primID].t;
    if (t == n.time || !n.timed[args->primID])
        return false;
    Vec3f const d = b.p1 - b.p0;
    float const s = std::clamp(dot(n.at - b.p0, d) / std::max(dot(d, d), 1e-20f), 0.0f, 1.0f);
    float const d2 = length_squared(b.p0 + d * s - n.at);
    if (!(d2 < args->query->radius * args->query->radius))
        return false;
    auto const farther = [](BeamNeighbours::Near a, BeamNeighbours::Near c) { return a.d2 < c.d2; };
    if (n.k == n.M)
        std::pop_heap(n.near, n.near + n.k--, farther);
    n.near[n.k++] = {d2, t};
    std::push_heap(n.near, n.near + n.k, farther);
    if (n.k < n.M)
        return false;
    args->query->radius = std::sqrt(n.near[0].d2);
    return true;
}

} // namespace

struct OCBeamMapImpl::State {
    State(OCDeviceImpl* d, OCBeamMapDesc const& dd)
        : device(d), desc(dd), headers(d), records(d), times(d) {}
    ~State() {
        clear();
        if (rtc)
            rtcReleaseDevice(rtc);
    }

    void clear() noexcept {
        if (scene)
            rtcReleaseScene(scene);
        scene = nullptr;
        headers.reset();
        records.reset();
        times.reset();
        n = record_bytes = 0;
    }

    // Embree's memory monitor [Emb]: bytes > 0 for an allocation, before it or (post) after
    // it, < 0 after a free. An allocation refused after it happened is still freed later, so
    // its bytes are owed, and paid before anything charged is released.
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
    // The first reason given since take_note(), from any thread.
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

    // MRS PhotonBeamBvh::build with bvh::new_scene's options, on a library task.
    void commit() {
        rtcGetDeviceError(rtc); // a stale error of this thread's, e.g. one a host never read
        take_note();
        scene = rtcNewScene(rtc);
        rtcSetSceneFlags(scene, static_cast<RTCSceneFlags>(desc.rtc_scene_flags));
        rtcSetSceneBuildQuality(scene, static_cast<RTCBuildQuality>(desc.rtc_build_quality));
        RTCGeometry geom = rtcNewGeometry(rtc, RTC_GEOMETRY_TYPE_USER);
        rtcSetGeometryUserPrimitiveCount(geom, n);
        rtcSetGeometryUserData(geom, headers.data());
        rtcSetGeometryBoundsFunction(geom, beam_bounds_cb, nullptr);
        rtcSetGeometryIntersectFunction(geom, beam_intersect_cb);
        rtcCommitGeometry(geom);
        rtcAttachGeometry(scene, geom);
        rtcReleaseGeometry(geom);
        rtcCommitScene(scene);
        // Each thread keeps its first error per device [Emb rtcGetDeviceError].
        RTCError const e = rtcGetDeviceError(rtc);
        std::string const reason = take_note();
        if (e != RTC_ERROR_NONE)
            throw Failure(code_of(e),
                          reason.empty() ? "beam BVH: Embree error " + std::to_string(e) : reason);
    }

    // MRS set_time_radii_: a timed beam's time kernel as a surface photon's (PhotonMap::build):
    // the Np nearest in time, its own photon's included, of its photon and the M timed beams
    // of other photons nearest its middle, each with its mirror images.
    void set_time_radii(float max_radius) {
        Header const* const beams = beams_at(headers.data());
        oc::detail::Buffer<uint8_t> timed(device);
        timed.resize(n, "beam time flags");
        uint32_t n_timed = 0;
        for (uint32_t i = 0; i < n; ++i)
            n_timed += timed[i] = times[i].h < 1.0f;
        int const np = static_cast<int>(desc.np);
        int const M = std::max(2 * np, static_cast<int>(std::cbrt(double(n_timed))));
        int const kept = np + 1;
        device->parallel_for(n / kBlock + (n % kBlock != 0), [&](uint32_t block) {
            oc::detail::Buffer<BeamNeighbours::Near> near(device);
            oc::detail::Buffer<float> dt(device);
            near.resize(static_cast<size_t>(M), "beam time widths");
            dt.resize(3 * static_cast<size_t>(M) + 3, "beam time widths");
            uint32_t const i0 = block * kBlock, i1 = i0 + std::min(kBlock, n - i0);
            for (uint32_t i = i0; i != i1; ++i) {
                if (!timed[i])
                    continue;
                Header const& b = beams[i];
                oc::PhotonTime& t = times[i];
                BeamNeighbours nb{
                    beams, times.data(), timed.data(), 0.5f * (b.p0 + b.p1), t.t, near.data(), M};
                RTCPointQuery q;
                q.x = nb.at.x;
                q.y = nb.at.y;
                q.z = nb.at.z;
                q.radius = max_radius;
                q.time = 0.0f;
                RTCPointQueryContext ctx;
                rtcInitPointQueryContext(&ctx);
                rtcPointQuery(scene, &q, &ctx, beam_neighbour_cb, &nb);
                // Too few to see a time: the whole shutter.
                t.h = 1.0f;
                if (nb.k + 1 < kept)
                    continue;
                dt[0] = 0.0f;
                dt[1] = 2.0f * t.t;
                dt[2] = 2.0f - 2.0f * t.t;
                for (int j = 0; j < nb.k; ++j) {
                    float const tj = near[size_t(j)].t;
                    dt[size_t(3 * j + 3)] = std::abs(tj - t.t);
                    dt[size_t(3 * j + 4)] = tj + t.t;
                    dt[size_t(3 * j + 5)] = 2.0f - tj - t.t;
                }
                std::nth_element(dt.begin(), dt.begin() + kept - 1, dt.begin() + 3 * nb.k + 3);
                t.h = std::min(*std::max_element(dt.begin(), dt.begin() + kept), 1.0f);
            }
        });
    }

    OCDeviceImpl* const device;
    OCBeamMapDesc const desc;
    RTCDevice rtc = nullptr;
    RTCScene scene = nullptr;
    oc::detail::Buffer<uint8_t> headers, records;
    oc::detail::Buffer<oc::PhotonTime> times;
    uint32_t n = 0, record_bytes = 0, generation = 0;
    std::atomic<int64_t> owed{0};
    std::mutex mutex;
    std::string why;
};

OCBeamMapImpl::OCBeamMapImpl(OCDeviceImpl* d, OCBeamMapDesc const& desc)
    : Object(d), s_(std::make_unique<State>(d, desc)) {
    State& s = *s_;
    if (desc.rtc_device) {
        s.rtc = static_cast<RTCDevice>(desc.rtc_device);
        rtcRetainDevice(s.rtc);
        return;
    }
    // The library's own, whose one monitor [Emb] puts the BVH in the budget. Embree runs
    // on the most threads its devices ask for, all for this one (Embree device.cpp
    // initTaskingSystem), so a host's "threads=N" lapses while the map lives.
    s.rtc = rtcNewDevice(nullptr);
    if (!s.rtc)
        throw Failure(code_of(rtcGetDeviceError(nullptr)), "beam BVH: rtcNewDevice failed");
    rtcSetDeviceMemoryMonitorFunction(s.rtc, State::monitor, &s);
    rtcSetDeviceErrorFunction(s.rtc, State::on_error, &s);
}

OCBeamMapImpl::~OCBeamMapImpl() = default;

void OCBeamMapImpl::clear() noexcept {
    ++s_->generation;
    s_->clear();
}

void OCBeamMapImpl::build(OCPassImpl& pass, float max_radius) {
    State& s = *s_;
    auto const start = std::chrono::steady_clock::now();
    oc::detail::Joined j = pass.take().join();
    try {
        s.record_bytes = pass.desc.record_bytes;
        s.headers = std::move(j.headers);
        s.records = std::move(j.records);
        s.times = std::move(j.times);
        s.n = j.n;
        if (s.n == 0)
            return;
        // Embree drops a box with a NaN, an Inf or a value past 1.844e18 [Emb rtcCommitScene],
        // or an empty one (a negative radius), which no gather or time width would then see.
        // oc_reserved is the build's, as a photon node's reserved fields are, so a C host's
        // unset one never reaches the map.
        auto* const beams = static_cast<Header*>(static_cast<void*>(s.headers.data()));
        for (uint32_t i = 0; i < s.n; ++i) {
            beams[i].oc_reserved = 0;
            Box const b = beam_bounds(beams[i]);
            for (int c = 0; c < 3; ++c)
                if (!(beams[i].radius >= 0.0f && b.lo[c] > -1.844e18f && b.hi[c] < 1.844e18f))
                    throw Failure(OC_ERROR_INVALID_ARGUMENT,
                                  "ocBeamMapBuild: beam " + std::to_string(i) +
                                      ": radius < 0 or NaN, or ends +- radius past 1.844e18");
        }
        device->parallel_for(1, [&](uint32_t) { s.commit(); });
        if (pass.desc.timed)
            s.set_time_radii(max_radius);
        std::chrono::duration<double> const seconds = std::chrono::steady_clock::now() - start;
        device->add_stat("beam_map.build_seconds", seconds.count());
        device->add_stat("beam_map.beams", s.n);
    } catch (...) {
        s.clear();
        throw;
    }
}

OCBeamMapData OCBeamMapImpl::data() const {
    State const& s = *s_;
    return {static_cast<OCBeamHeader const*>(static_cast<void const*>(s.headers.data())),
            s.records.data(),
            s.times.empty()
                ? nullptr
                : static_cast<OCPhotonTime const*>(static_cast<void const*>(s.times.data())),
            s.n,
            s.record_bytes,
            s.generation};
}

// MRS PhotonBeamBvh::gather_: one ray over the window.
void OCBeamMapImpl::gather(OCBeamQuery const& q, OCBeamVisitFunction visit, void* user) const {
    // Embree's rays: a segment in [0, inf] [Emb rtcIntersect1], from a finite origin along a
    // finite direction. On others its culling (by max(t_near, 0), say) and beam::hit disagree.
    bool ray = q.t_near >= 0.0f && q.t_far >= 0.0f;
    for (int c = 0; c < 3; ++c)
        ray = ray && std::isfinite(q.origin[c]) && std::isfinite(q.dir[c]);
    if (!ray)
        throw Failure(OC_ERROR_INVALID_ARGUMENT, "ocBeamMapGather: t_near or t_far < 0 or NaN, "
                                                 "or a non-finite origin or dir");
    if (!s_->scene)
        return;

    GatherContext ctx;
    rtcInitRayQueryContext(&ctx.base);
    ctx.q = {{q.origin[0], q.origin[1], q.origin[2]},
             {q.dir[0], q.dir[1], q.dir[2]},
             q.t_near,
             q.t_far,
             q.u_width,
             q.w_pixel,
             q.time};
    ctx.times = s_->times.empty() ? nullptr : s_->times.data();
    ctx.visit = visit;
    ctx.user = user;

    RTCRayHit rh{};
    rh.ray.org_x = q.origin[0];
    rh.ray.org_y = q.origin[1];
    rh.ray.org_z = q.origin[2];
    rh.ray.dir_x = q.dir[0];
    rh.ray.dir_y = q.dir[1];
    rh.ray.dir_z = q.dir[2];
    rh.ray.tnear = q.t_near;
    rh.ray.tfar = q.t_far;
    rh.ray.mask = 0xFFFFFFFFu;
    rh.hit.geomID = RTC_INVALID_GEOMETRY_ID;

    RTCIntersectArguments ia;
    rtcInitIntersectArguments(&ia);
    ia.context = &ctx.base;
    rtcIntersect1(s_->scene, &rh, &ia);
    if (ctx.error)
        std::rethrow_exception(ctx.error);
}

OC_API_NAMESPACE_END
