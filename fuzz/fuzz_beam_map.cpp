// libFuzzer over beam maps: a beam pass's append, ocBeamMapBuild on a host Embree device,
// and ocBeamMapGather, each outcome checked against opencaustics.h.
#include <climits>
#include <cmath>
#include <cstring>
#include <embree4/rtcore.h>
#include <vector>

#include "fuzz.h"

extern "C" int LLVMFuzzerTestOneInput(uint8_t const* bytes, size_t size) {
    FuzzedDataProvider p(bytes, size);
    ocfuzz::Serial& s = ocfuzz::serial();
    // The BVH builds on Embree's tasking, not the dispatcher, so the host's device has one
    // thread (opencaustics.h OCBeamMapDesc), and its monitor counts with the library's
    // reservations: the input's refusal reaches the BVH too.
    static RTCDevice const rtc = [&] {
        RTCDevice d = rtcNewDevice("threads=1");
        rtcSetDeviceMemoryMonitorFunction(
            d, [](void* u, ssize_t b, bool post) { return ocfuzz::Serial::memory(u, b, post); },
            &s);
        return d;
    }();
    s.start(p);

    // Counts over their full types (huge counts), the rest raw bits.
    oc::BeamMapDesc bd;
    bd.rtc_device = rtc;
    bd.np = p.ConsumeIntegral<uint32_t>();
    bd.rtc_build_quality = p.ConsumeIntegral<uint32_t>();
    bd.rtc_scene_flags = p.ConsumeIntegral<uint8_t>() &
                         (RTC_SCENE_FLAG_DYNAMIC | RTC_SCENE_FLAG_COMPACT | RTC_SCENE_FLAG_ROBUST);
    OCPassDesc pd;
    ocPassDescInit(&pd);
    pd.kind = OC_PASS_BEAMS;
    pd.timed = p.ConsumeBool();
    pd.record_bytes = p.ConsumeIntegralInRange<uint32_t>(0, 8);
    pd.capacity = p.ConsumeIntegral<int64_t>();
    float const max_radius = ocfuzz::any_float(p);
    OCBeamQuery queries[8];
    uint32_t const n_queries = p.ConsumeIntegralInRange<uint32_t>(0, 8);
    for (uint32_t q = 0; q < n_queries; ++q)
        for (float* f :
             {&queries[q].origin[0], &queries[q].origin[1], &queries[q].origin[2],
              &queries[q].dir[0], &queries[q].dir[1], &queries[q].dir[2], &queries[q].t_near,
              &queries[q].t_far, &queries[q].u_width, &queries[q].w_pixel, &queries[q].time})
            *f = ocfuzz::any_float(p);

    // H3's raw values, the library's own fields too (oc_reserved is the build's).
    size_t const stride = sizeof(OCBeamHeader) + (pd.timed ? sizeof(OCPhotonTime) : 0);
    uint32_t const n = static_cast<uint32_t>(p.remaining_bytes() / stride);
    std::vector<uint8_t> const raw = p.ConsumeBytes<uint8_t>(n * stride);
    std::vector<OCBeamHeader> headers(n);
    std::vector<OCPhotonTime> times(pd.timed ? n : 0);
    std::vector<uint8_t> records(size_t{n} * pd.record_bytes, 7);
    int64_t kept = 0;
    bool refused = false; // a kept beam the build refuses (opencaustics.h:142-144), without DAZ
    for (uint32_t i = 0; i < n; ++i) {
        std::memcpy(&headers[i], &raw[i * stride], sizeof(OCBeamHeader));
        if (pd.timed)
            std::memcpy(&times[i], &raw[i * stride + sizeof(OCBeamHeader)], sizeof(OCPhotonTime));
        bool finite = !pd.timed || (std::isfinite(times[i].t) && std::isfinite(times[i].h));
        for (int c = 0; c < 3; ++c)
            finite = finite && std::isfinite(headers[i].p0[c]) && std::isfinite(headers[i].p1[c]);
        kept += finite;
        OCBeamHeader const& b = headers[i];
        bool in = b.radius >= 0.0f;
        for (int c = 0; c < 3; ++c)
            for (float x : {b.p0[c], b.p1[c]})
                in = in && x - b.radius > -1.844e18f && x + b.radius < 1.844e18f;
        refused |= finite && !in;
    }

    oc::BeamMap map(s.device, bd);
    if (!map) {
        OC_FUZZ_CHECK(s.error() == OC_ERROR_INVALID_ARGUMENT &&
                      (bd.np < 1 || bd.np > (INT_MAX - 3) / 6 || bd.rtc_build_quality > 2));
        s.finish();
        return 0;
    }
    OC_FUZZ_CHECK(s.error() == OC_ERROR_NONE);
    OCPass const pass = ocNewPass(s.device.get(), &pd);
    if (!pass) {
        OC_FUZZ_CHECK(pd.capacity < 0 && s.error() == OC_ERROR_INVALID_ARGUMENT);
        map = {};
        s.finish();
        return 0;
    }
    // As fuzz_photon_map's: the pass holds every beam with finite ends, or fails as a whole.
    bool const appended =
        ocPassAppend(pass, 0, headers.data(), records.data(), pd.timed ? times.data() : nullptr, n);
    OCError e = s.error();
    OC_FUZZ_CHECK(appended ? e == OC_ERROR_NONE && ocPassCount(pass) == kept
                           : e == (kept > ocPassCapacity(pass) ? OC_ERROR_CAPACITY
                                                               : OC_ERROR_OUT_OF_MEMORY) &&
                                 ocPassFailed(pass) && ocPassCount(pass) == 0);

    // A refused beam or a failed pass fails the build, which leaves the map empty
    // (opencaustics.h:142-144, 543-548).
    bool const built = ocBeamMapBuild(map.get(), pass, max_radius);
    e = s.error();
    OCBeamMapData d{};
    OC_FUZZ_CHECK(ocBeamMapGetData(map.get(), &d));
    if (!(max_radius > 0.0f)) // refused arguments leave the pass
        OC_FUZZ_CHECK(!built && e == OC_ERROR_INVALID_ARGUMENT &&
                      ocPassCount(pass) == (appended ? kept : 0) &&
                      ocPassFailed(pass) == !appended);
    if (built)
        OC_FUZZ_CHECK(e == OC_ERROR_NONE && appended && d.count == kept && ocPassCount(pass) == 0 &&
                      !refused);
    else
        OC_FUZZ_CHECK((e == OC_ERROR_INVALID_ARGUMENT || e == OC_ERROR_CAPACITY ||
                       e == OC_ERROR_OUT_OF_MEMORY) &&
                      d.count == 0 && !d.headers && !d.records && !d.times);
    OC_FUZZ_CHECK(e != OC_ERROR_INVALID_ARGUMENT || !(max_radius > 0.0f) || refused);

    // A query with a finite origin and dir and t_near, t_far >= 0 gathers; each visit is a
    // beam with a time weight > 0 (opencaustics.h:511-537) and k = 1 / (2 wr), wr > 1e-7
    // (beam.h hit), NaN where u_width is, which hit's clamp keeps.
    for (uint32_t q = 0; q < n_queries; ++q) {
        struct Visits {
            OCBeamQuery const& q;
            uint32_t n;
        } x{queries[q], d.count};
        bool valid = x.q.t_near >= 0.0f && x.q.t_far >= 0.0f;
        for (int c = 0; c < 3; ++c)
            valid = valid && std::isfinite(x.q.origin[c]) && std::isfinite(x.q.dir[c]);
        bool const ok = ocBeamMapGather(
            map.get(), &x.q,
            [](void* u, uint32_t i, OCBeamHit const* h, float kt) {
                Visits const& v = *static_cast<Visits const*>(u);
                OC_FUZZ_CHECK(i < v.n && kt > 0.0f &&
                              ((h->k > 0.0f && std::isfinite(h->k)) || std::isnan(v.q.u_width)));
            },
            &x);
        OC_FUZZ_CHECK(ok == valid && s.error() == (ok ? OC_ERROR_NONE : OC_ERROR_INVALID_ARGUMENT));
    }

    ocReleasePass(pass);
    map = {};
    s.finish();
    return 0;
}
