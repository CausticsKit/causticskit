// libFuzzer over photon map builds (PLAN.md 9: NaN, Inf, coincident, empty and huge counts):
// a pass's appends, ocPhotonMapBuild under the input's budget and refusal, then
// ocPhotonMapGather and oc::gather_ray on the map, each outcome checked against
// opencaustics.h.
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <utility>
#include <vector>

#include "fuzz.h"
#include "support.h"

namespace {

using Found = std::vector<std::pair<uint32_t, float>>;

struct Deposits {
    std::vector<OCPhotonHeader> headers;
    std::vector<OCPhotonTime> times;
    std::vector<uint8_t> records;
};

// The deposits of headers[lo, hi) an append keeps (opencaustics.h ocPassAppend).
int64_t finite(Deposits const& in, bool timed, uint32_t lo, uint32_t hi) {
    int64_t n = 0;
    for (uint32_t i = lo; i < hi; ++i)
        n += std::isfinite(in.headers[i].pos[0]) && std::isfinite(in.headers[i].pos[1]) &&
             std::isfinite(in.headers[i].pos[2]) &&
             (!timed || (std::isfinite(in.times[i].t) && std::isfinite(in.times[i].h)));
    return n;
}

OCPhotonMapData data(oc::PhotonMap const& m) {
    OCPhotonMapData d{};
    OC_FUZZ_CHECK(ocPhotonMapGetData(m.get(), &d));
    return d;
}

void put(float* to, oc::Vec3f x) {
    to[0] = x.x;
    to[1] = x.y;
    to[2] = x.z;
}

bool same(void const* a, void const* b, size_t bytes) {
    return bytes == 0 || (a && b && !std::memcmp(a, b, bytes));
}

} // namespace

extern "C" int LLVMFuzzerTestOneInput(uint8_t const* bytes, size_t size) {
    FuzzedDataProvider p(bytes, size);
    ocfuzz::Serial& s = ocfuzz::serial();
    s.start(p);

    // meshoptimizer's clusterfuzz: points on a grid of 10, most of them coincident, just past
    // the build's task grain (photon_map.cpp kChunk and kTreeTask, 2^10), since a Knn build
    // over coincident points is quadratic; else H3's raw values. Counts take their full types
    // (huge counts), the rest of each desc raw bits.
    bool const grid = p.ConsumeBool();
    uint32_t const n_grid = grid ? p.ConsumeIntegralInRange<uint32_t>(0, (1u << 10) + 64) : 0;
    octest::Rng rng{p.ConsumeIntegral<uint64_t>()};
    float const scale = ocfuzz::any_float(p), radius = ocfuzz::any_float(p);
    float const width = ocfuzz::any_float(p);
    auto const point = [&] {
        oc::Vec3f x;
        for (int a = 0; a < 3; ++a)
            x[a] = grid ? static_cast<float>(rng.next() % 10) * scale : ocfuzz::any_float(p);
        return x;
    };
    OCPassDesc pd;
    ocPassDescInit(&pd);
    pd.timed = p.ConsumeBool();
    pd.record_bytes = p.ConsumeIntegralInRange<uint32_t>(0, 8);
    pd.capacity = p.ConsumeIntegral<int64_t>();
    OCRadiusDesc r;
    ocRadiusDescInit(&r);
    r.policy = p.PickValueInArray(
        {OC_RADIUS_KNN, OC_RADIUS_GLOBAL, OC_RADIUS_PER_QUERY, OC_RADIUS_DEPOSITED});
    r.knn = p.ConsumeIntegral<uint32_t>();
    r.max_radius = ocfuzz::any_float(p);
    OCKernel const kernel = p.PickValueInArray({OC_KERNEL_CONE, OC_KERNEL_UNIFORM});

    OCQuery queries[8];
    uint32_t const n_queries = p.ConsumeIntegralInRange<uint32_t>(0, 8);
    for (uint32_t q = 0; q < n_queries; ++q) {
        put(queries[q].x, point());
        queries[q].u = ocfuzz::any_float(p);
        queries[q].r = ocfuzz::any_float(p);
        queries[q].time = ocfuzz::any_float(p);
    }
    oc::RayQuery rays[8];
    oc::Kernel ray_kernels[8];
    uint32_t const n_rays = p.ConsumeIntegralInRange<uint32_t>(0, 8);
    for (uint32_t q = 0; q < n_rays; ++q) {
        rays[q].o = point();
        rays[q].d = {ocfuzz::any_float(p), ocfuzz::any_float(p), ocfuzz::any_float(p)};
        rays[q].t0 = ocfuzz::any_float(p);
        rays[q].t1 = ocfuzz::any_float(p);
        rays[q].r0 = ocfuzz::any_float(p);
        rays[q].dr = ocfuzz::any_float(p);
        rays[q].time = ocfuzz::any_float(p);
        ray_kernels[q] =
            p.PickValueInArray({oc::Kernel::Cone, oc::Kernel::Uniform, oc::Kernel::Biweight});
    }

    r.r0 = ocfuzz::any_float(p);
    r.alpha = ocfuzz::any_float(p);
    // Global's radius is O(pass) (radius.h), about 5 s at UINT32_MAX (test_core.cpp), which
    // would time every such input out: 2^20 passes take milliseconds.
    r.pass = p.ConsumeIntegralInRange<uint32_t>(0, 1u << 20);
    r.dims = p.ConsumeIntegral<uint32_t>();
    uint32_t blocks[4];
    uint32_t const n_blocks = p.ConsumeIntegralInRange<uint32_t>(1, 4);
    for (uint32_t& b : blocks)
        b = p.ConsumeIntegral<uint32_t>();

    Deposits in;
    size_t const stride = sizeof(float[4]) + (pd.timed ? sizeof(OCPhotonTime) : 0);
    uint32_t const n = grid ? n_grid : static_cast<uint32_t>(p.remaining_bytes() / stride);
    std::vector<uint8_t> const raw = p.ConsumeBytes<uint8_t>(grid ? 0 : n * stride);
    in.headers.resize(n);
    in.times.resize(pd.timed ? n : 0);
    in.records.resize(size_t{n} * pd.record_bytes);
    for (uint32_t i = 0; i < n; ++i) {
        OCPhotonHeader& h = in.headers[i];
        if (grid) {
            put(h.pos, point());
            h.radius = radius;
            if (pd.timed)
                in.times[i] = {rng.u(), width};
        } else {
            std::memcpy(&h, &raw[i * stride], sizeof(float[4])); // pos, radius
            if (pd.timed)
                std::memcpy(&in.times[i], &raw[i * stride + sizeof(float[4])],
                            sizeof(OCPhotonTime));
        }
        h.host_bits = static_cast<uint16_t>(i);
        for (uint32_t b = 0; b < pd.record_bytes; ++b)
            in.records[size_t{i} * pd.record_bytes + b] = static_cast<uint8_t>(i + b);
    }

    oc::Device const& d = s.device;
    OCPass const pass = ocNewPass(d.get(), &pd);
    if (!pass) {
        OC_FUZZ_CHECK(pd.capacity < 0 && s.error() == OC_ERROR_INVALID_ARGUMENT);
        s.finish();
        return 0;
    }
    // A pass fails as a whole, past its capacity or the budget: every later append returns
    // false and does nothing, and it holds the deposits of the appends before
    // (opencaustics.h:195-210).
    int64_t held = 0;
    OCError failed = OC_ERROR_NONE;
    for (uint32_t b = 0; b < n_blocks; ++b) {
        uint32_t const lo = n * b / n_blocks, hi = n * (b + 1) / n_blocks;
        int64_t const kept = finite(in, pd.timed, lo, hi);
        bool const ok = ocPassAppend(pass, blocks[b], in.headers.data() + lo,
                                     in.records.data() + size_t{lo} * pd.record_bytes,
                                     pd.timed ? in.times.data() + lo : nullptr, hi - lo);
        OCError const e = s.error();
        if (failed) {
            OC_FUZZ_CHECK(!ok && e == OC_ERROR_NONE);
        } else if (ok) {
            OC_FUZZ_CHECK(e == OC_ERROR_NONE && held + kept <= ocPassCapacity(pass));
            held += kept;
        } else {
            OC_FUZZ_CHECK(e == (held + kept > ocPassCapacity(pass) ? OC_ERROR_CAPACITY
                                                                   : OC_ERROR_OUT_OF_MEMORY));
            failed = e;
        }
        OC_FUZZ_CHECK(ocPassFailed(pass) == (failed != OC_ERROR_NONE) && ocPassCount(pass) == held);
    }

    // A build takes the pass, or refuses its arguments and leaves it; either way a map that
    // did not build is empty (opencaustics.h:270-279).
    oc::PhotonMap map(d);
    bool const built = ocPhotonMapBuild(map.get(), pass, &r);
    OCError const e = s.error();
    OCPhotonMapData const m = data(map);
    bool const left = ocPassCount(pass) == held && ocPassFailed(pass) == (failed != OC_ERROR_NONE);
    if (built) {
        OC_FUZZ_CHECK(e == OC_ERROR_NONE && !failed && !(pd.timed && r.policy != OC_RADIUS_KNN));
        // Deposited: NaN or negative fails the build (opencaustics.h:222-223), which compares
        // under DAZ.
        for (uint32_t i = 0; r.policy == OC_RADIUS_DEPOSITED && i < n; ++i)
            OC_FUZZ_CHECK(!finite(in, pd.timed, i, i + 1) || in.headers[i].radius > -FLT_MIN);
        OC_FUZZ_CHECK(m.count == held && ocPassCount(pass) == 0 && !ocPassFailed(pass));
    } else {
        OC_FUZZ_CHECK(m.count == 0 && !m.nodes && !m.records && !m.times);
        if (e == OC_ERROR_UNSUPPORTED)
            OC_FUZZ_CHECK(pd.timed && r.policy != OC_RADIUS_KNN && left);
        else if (e == OC_ERROR_INVALID_ARGUMENT)
            OC_FUZZ_CHECK(left || (ocPassCount(pass) == 0 && !ocPassFailed(pass)));
        else
            OC_FUZZ_CHECK(e != OC_ERROR_NONE && (e == failed || e == OC_ERROR_OUT_OF_MEMORY) &&
                          ocPassCount(pass) == 0 && !ocPassFailed(pass));
    }

    // Lookups find what brute force finds, each deposit once, with a finite weight > 0
    // (photon.h).
    oc::PhotonMapView<uint8_t> v{reinterpret_cast<oc::PhotonNode const*>(m.nodes),
                                 static_cast<uint8_t const*>(m.records),
                                 reinterpret_cast<oc::PhotonTime const*>(m.times), m.count};
    OC_FUZZ_CHECK(ocPhotonMapGetBounds(map.get(), &v.lo.x, &v.hi.x));
    for (uint32_t q = 0; q < n_queries; ++q) {
        Found got;
        OC_FUZZ_CHECK(ocPhotonMapGather(
            map.get(), &queries[q], kernel,
            [](void* user, uint32_t i, float w) { static_cast<Found*>(user)->push_back({i, w}); },
            &got));
        std::sort(got.begin(), got.end());
        for (size_t k = 0; k < got.size(); ++k)
            OC_FUZZ_CHECK(got[k].first < m.count && got[k].second > 0.0f &&
                          std::isfinite(got[k].second) &&
                          (k == 0 || got[k].first != got[k - 1].first));
        if (m.count <= 256) {
            OCQuery const& x = queries[q];
            oc::Query const query{{x.x[0], x.x[1], x.x[2]}, x.u, x.r, x.time};
            OC_FUZZ_CHECK(got == octest::brute_gather(v.nodes, v.times, v.n, query,
                                                      kernel == OC_KERNEL_CONE
                                                          ? oc::Kernel::Cone
                                                          : oc::Kernel::Uniform));
        }
    }
    // gather_ray's segment: d of unit length, 0 <= t0, r0 and dr >= 0, r0 > 0 if dr > 0
    // (photon.h RayQuery).
    for (uint32_t q = 0; q < n_rays; ++q) {
        oc::RayQuery& ray = rays[q];
        float const len = length(ray.d);
        ray.d = ray.d / len;
        ray.t0 = std::abs(ray.t0);
        ray.r0 = std::abs(ray.r0);
        ray.dr = std::abs(ray.dr);
        if (!(len > 0.0f && std::isfinite(len)) || !std::isfinite(ray.o.x) ||
            !std::isfinite(ray.o.y) || !std::isfinite(ray.o.z) || !(ray.t0 <= ray.t1) ||
            std::isnan(ray.r0 + ray.dr) || (ray.dr > 0.0f && ray.r0 == 0.0f))
            continue;
        oc::gather_ray(v, ray, ray_kernels[q], [&](uint32_t i, float t, float w) {
            OC_FUZZ_CHECK(i < m.count && t >= ray.t0 && t < ray.t1 && w > 0.0f && std::isfinite(w));
        });
    }

    // The same map on four threads, bitwise (PLAN.md 7, Determinism), which its budget, at
    // least the input's, must build too.
    if (built) {
        static oc::Device const threaded = [] {
            oc::DeviceDesc dd;
            dd.dispatch = octest::pool_dispatch;
            dd.memory_budget = 64 << 20;
            return oc::Device(dd);
        }();
        OCPass const p2 = ocNewPass(threaded.get(), &pd);
        for (uint32_t b = 0; b < n_blocks; ++b) {
            uint32_t const lo = n * b / n_blocks, hi = n * (b + 1) / n_blocks;
            ocPassAppend(p2, blocks[b], in.headers.data() + lo,
                         in.records.data() + size_t{lo} * pd.record_bytes,
                         pd.timed ? in.times.data() + lo : nullptr, hi - lo);
        }
        oc::PhotonMap map2(threaded);
        OC_FUZZ_CHECK(ocPhotonMapBuild(map2.get(), p2, &r));
        OCPhotonMapData const m2 = data(map2);
        OC_FUZZ_CHECK(m2.count == m.count && m2.record_bytes == m.record_bytes &&
                      same(m.nodes, m2.nodes, m.count * sizeof(OCPhotonHeader)) &&
                      same(m.records, m2.records, size_t{m.count} * m.record_bytes) &&
                      !m.times == !m2.times &&
                      same(m.times, m2.times, m.times ? m.count * sizeof(OCPhotonTime) : 0));
        threaded.error();
        ocReleasePass(p2);
        map2 = {};
        OC_FUZZ_CHECK(threaded.stat("memory.bytes") == 0.0);
    }
    ocReleasePass(pass);
    map = {};
    s.finish();
    return 0;
}
