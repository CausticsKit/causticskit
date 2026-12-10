// libFuzzer over beam maps: a beam pass's append, cskBeamMapBuild on a host Embree device,
// and cskBeamMapGather, each outcome checked against causticskit.h.
#include <climits>
#include <cmath>
#include <cstring>
#include <embree4/rtcore.h>
#include <vector>
#if defined(__x86_64__)
#include <xmmintrin.h>
#endif

#include "fuzz.h"

extern "C" int LLVMFuzzerTestOneInput(uint8_t const* bytes, size_t size) {
    FuzzedDataProvider p(bytes, size);
    cskfuzz::Serial& s = cskfuzz::serial();
    // The BVH builds on Embree's tasking, not the dispatcher, so the host's device has one
    // thread (causticskit.h CSKBeamMapDesc), and its monitor counts with the library's
    // reservations: the input's refusal reaches the BVH too.
    static RTCDevice const rtc = [&] {
        RTCDevice d = rtcNewDevice("threads=1");
        rtcSetDeviceMemoryMonitorFunction(
            d, [](void* u, ssize_t b, bool post) { return cskfuzz::Serial::memory(u, b, post); },
            &s);
        return d;
    }();
    s.start(p);

    // Counts over their full types (huge counts), the rest raw bits.
    csk::BeamMapDesc bd;
    bd.rtc_device = rtc;
    bd.np = p.ConsumeIntegral<uint32_t>();
    bd.rtc_build_quality = p.ConsumeIntegral<uint32_t>();
    bd.rtc_scene_flags = p.ConsumeIntegral<uint8_t>() &
                         (RTC_SCENE_FLAG_DYNAMIC | RTC_SCENE_FLAG_COMPACT | RTC_SCENE_FLAG_ROBUST);
    CSKPassDesc pd;
    cskPassDescInit(&pd);
    pd.kind = CSK_PASS_BEAMS;
    pd.timed = p.ConsumeBool();
    pd.record_bytes = p.ConsumeIntegralInRange<uint32_t>(0, 8);
    pd.capacity = p.ConsumeIntegral<int64_t>();
    float const max_radius = cskfuzz::any_float(p);
    CSKBeamQuery queries[8];
    uint32_t const n_queries = p.ConsumeIntegralInRange<uint32_t>(0, 8);
    for (uint32_t q = 0; q < n_queries; ++q)
        for (float* f :
             {&queries[q].origin[0], &queries[q].origin[1], &queries[q].origin[2],
              &queries[q].dir[0], &queries[q].dir[1], &queries[q].dir[2], &queries[q].t_near,
              &queries[q].t_far, &queries[q].u_width, &queries[q].w_pixel, &queries[q].time})
            *f = cskfuzz::any_float(p);
    // Last before the beams, so that older corpus inputs keep their earlier fields.
    for (float* f : {&bd.pixel_footprint.eye[0], &bd.pixel_footprint.eye[1],
                     &bd.pixel_footprint.eye[2], &bd.pixel_footprint.angle})
        *f = cskfuzz::any_float(p);
    csk::beam::PixelFootprint const foot = csk::detail::footprint(bd.pixel_footprint);
    bool const foot_ok = std::isfinite(foot.eye.x) && std::isfinite(foot.eye.y) &&
                         std::isfinite(foot.eye.z) && std::isfinite(foot.angle) &&
                         foot.angle >= 0.0f;

    // H3's raw values, the library's own fields too (csk_reserved is the build's).
    size_t const stride = sizeof(CSKBeamHeader) + (pd.timed ? sizeof(CSKPhotonTime) : 0);
    uint32_t const n = static_cast<uint32_t>(p.remaining_bytes() / stride);
    std::vector<uint8_t> const raw = p.ConsumeBytes<uint8_t>(n * stride);
    std::vector<CSKBeamHeader> headers(n);
    std::vector<CSKPhotonTime> times(pd.timed ? n : 0);
    std::vector<uint8_t> records(size_t{n} * pd.record_bytes, 7);
    int64_t kept = 0;
    // a kept beam the build refuses (causticskit.h CSKBeamHeader), without DAZ
    bool refused = false;
    for (uint32_t i = 0; i < n; ++i) {
        std::memcpy(&headers[i], &raw[i * stride], sizeof(CSKBeamHeader));
        if (pd.timed)
            std::memcpy(&times[i], &raw[i * stride + sizeof(CSKBeamHeader)], sizeof(CSKPhotonTime));
        bool finite = !pd.timed || (std::isfinite(times[i].t) && std::isfinite(times[i].h));
        for (int c = 0; c < 3; ++c)
            finite = finite && std::isfinite(headers[i].p0[c]) && std::isfinite(headers[i].p1[c]);
        kept += finite;
        csk::beam::Header b;
        std::memcpy(&b, &headers[i], sizeof(b)); // the C ABI's beam is the core's
        bool in = b.radius >= 0.0f && b.cone_slope >= 0.0f;
        auto const box = csk::beam::bounds(b, foot);
        for (int c = 0; c < 3; ++c)
            in = in && box.lo[c] > -1.844e18f && box.hi[c] < 1.844e18f;
        refused |= finite && !in;
    }

    csk::BeamMap map(s.device, bd);
    if (!map) {
        CSK_FUZZ_CHECK(
            s.error() == CSK_ERROR_INVALID_ARGUMENT &&
            (bd.np < 1 || bd.np > (INT_MAX - 3) / 6 || bd.rtc_build_quality > 2 || !foot_ok));
        s.finish();
        return 0;
    }
    CSK_FUZZ_CHECK(s.error() == CSK_ERROR_NONE);
    CSKPass const pass = cskNewPass(s.device.get(), &pd);
    if (!pass) {
        CSK_FUZZ_CHECK(pd.capacity < 0 && s.error() == CSK_ERROR_INVALID_ARGUMENT);
        map = {};
        s.finish();
        return 0;
    }
    // As fuzz_photon_map's: the pass holds every beam with finite ends, or fails as a whole.
    bool const appended = cskPassAppend(pass, 0, headers.data(), records.data(),
                                        pd.timed ? times.data() : nullptr, n);
    CSKError e = s.error();
    CSK_FUZZ_CHECK(appended ? e == CSK_ERROR_NONE && cskPassCount(pass) == kept
                            : e == (kept > cskPassCapacity(pass) ? CSK_ERROR_CAPACITY
                                                                 : CSK_ERROR_OUT_OF_MEMORY) &&
                                  cskPassFailed(pass) && cskPassCount(pass) == 0);

    // A refused beam or a failed pass fails the build, which leaves the map empty
    // (causticskit.h CSKBeamHeader, cskBeamMapBuild).
    bool const built = cskBeamMapBuild(map.get(), pass, max_radius);
    e = s.error();
    CSKBeamMapData d{};
    CSK_FUZZ_CHECK(cskBeamMapGetData(map.get(), &d));
    if (!(max_radius > 0.0f)) // refused arguments leave the pass
        CSK_FUZZ_CHECK(!built && e == CSK_ERROR_INVALID_ARGUMENT &&
                       cskPassCount(pass) == (appended ? kept : 0) &&
                       cskPassFailed(pass) == !appended);
    if (built)
        CSK_FUZZ_CHECK(e == CSK_ERROR_NONE && appended && d.count == kept &&
                       cskPassCount(pass) == 0 && !refused);
    else
        CSK_FUZZ_CHECK((e == CSK_ERROR_INVALID_ARGUMENT || e == CSK_ERROR_CAPACITY ||
                        e == CSK_ERROR_OUT_OF_MEMORY) &&
                       d.count == 0 && !d.headers && !d.records && !d.times);
    CSK_FUZZ_CHECK(e != CSK_ERROR_INVALID_ARGUMENT || !(max_radius > 0.0f) || refused);

    // A query with its origin and dir within +-1.844e18 and t_near, t_far >= 0 gathers, in
    // a host's FTZ and DAZ (mr-sanders' mode) as without; each visit is a beam with a time
    // weight > 0 (causticskit.h CSKBeamQuery, CSKBeamVisitFunction) and k = 1 / (2 wr),
    // wr > 1e-7 (beam.h hit).
    for (uint32_t q = 0; q < 2 * n_queries; ++q) {
        struct Visits {
            CSKBeamQuery const& q;
            uint32_t n;
        } x{queries[q / 2], d.count};
#if defined(__x86_64__)
        struct Csr {
            unsigned const saved = _mm_getcsr();
            ~Csr() { _mm_setcsr(saved); }
        } const csr;
        if (q & 1u)
            _mm_setcsr(csr.saved | 0x8040u); // FTZ | DAZ
#endif
        // In the gather's mode: DAZ reads a negative subnormal end as -0, which is >= 0.
        bool valid = x.q.t_near >= 0.0f && x.q.t_far >= 0.0f;
        for (int c = 0; c < 3; ++c)
            valid =
                valid && std::abs(x.q.origin[c]) <= 1.844e18f && std::abs(x.q.dir[c]) <= 1.844e18f;
        bool const ok = cskBeamMapGather(
            map.get(), &x.q,
            [](void* u, uint32_t i, CSKBeamHit const* h, float kt) {
                Visits const& v = *static_cast<Visits const*>(u);
                CSK_FUZZ_CHECK(i < v.n && kt > 0.0f && h->k > 0.0f && std::isfinite(h->k));
            },
            &x);
        CSK_FUZZ_CHECK(ok == valid &&
                       s.error() == (ok ? CSK_ERROR_NONE : CSK_ERROR_INVALID_ARGUMENT));
    }

    cskReleasePass(pass);
    map = {};
    s.finish();
    return 0;
}
