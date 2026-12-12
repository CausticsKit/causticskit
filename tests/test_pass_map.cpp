// Photon maps built from passes: the same map whatever the threads, brute force, and the failure
// contract.
#include <causticskit/causticskit.hpp>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

#include <gtest/gtest.h>

#include "support.h"

CSK_NAMESPACE_USE

namespace {

using Device = std::unique_ptr<CSKDeviceImpl, decltype(&cskReleaseDevice)>;
using Store = std::unique_ptr<CSKPhotonDepositsImpl, decltype(&cskReleasePhotonDeposits)>;
using Map = std::unique_ptr<CSKPhotonMapImpl, decltype(&cskReleasePhotonMap)>;

float const kInf = std::numeric_limits<float>::infinity();
float const kNan = std::numeric_limits<float>::quiet_NaN();
float const kMax = std::numeric_limits<float>::max();
csk::Luminance const kLum{{0.2722f, 0.6741f, 0.0537f}}; // ACEScg's

// A deposit's payload: its index in the input, which shows the order, and its flux.
struct Payload {
    uint32_t index = 0;
    csk::Vec3f flux;
};

struct Input {
    std::vector<CSKPhotonHeader> headers;
    std::vector<Payload> records;
    std::vector<CSKPhotonTime> times; // empty: untimed

    uint32_t size() const { return static_cast<uint32_t>(headers.size()); }
    bool timed() const { return !times.empty(); }
    void add(csk::Vec3f x, float radius, float flux, CSKPhotonTime const* t) {
        CSKPhotonHeader h{};
        h.pos[0] = x.x;
        h.pos[1] = x.y;
        h.pos[2] = x.z;
        h.radius = radius;
        h.csk_reserved = kNan; // the build's, whatever the host left
        h.csk_reserved2 = 3;
        h.host_bits = static_cast<uint16_t>(headers.size());
        records.push_back({size(), {flux, flux, flux}});
        headers.push_back(h);
        if (t)
            times.push_back(*t);
    }
};

csk::Vec3f pos(CSKPhotonHeader const& h) {
    return {h.pos[0], h.pos[1], h.pos[2]};
}

// Uniform, planar (a caustic's receiver), clustered, duplicated and gridded positions. Timed, a
// third of the paths meet nothing that moves.
Input random_input(uint32_t n, uint32_t seed, bool timed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(0.f, 1.f);
    std::normal_distribution<float> g(0.f, 0.02f);
    csk::Vec3f const centres[3] = {{0.3f, 0.6f, 0.5f}, {0.7f, 0.2f, 0.5f}, {0.5f, 0.5f, 0.1f}};
    auto const grid = [&] { return static_cast<float>(rng() % 8) / 8.0f; };
    Input in;
    for (uint32_t i = 0; i < n; ++i) {
        csk::Vec3f x;
        if (i % 5 == 0) {
            x = {u(rng), u(rng), u(rng)};
        } else if (i % 5 == 1) {
            x = {u(rng), u(rng), 0.0f};
        } else if (i % 5 == 2) {
            csk::Vec3f const c = centres[rng() % 3];
            x = {c.x + g(rng), c.y + g(rng), c.z + g(rng)};
        } else if (i % 5 == 3 && i > 5) {
            x = pos(in.headers[rng() % i]);
        } else {
            x = {grid(), grid(), 0.25f};
        }
        CSKPhotonTime const t{u(rng), i % 3 ? 0.0f : 1.0f};
        float const radius = 0.005f + 0.03f * u(rng);
        in.add(x, radius, 0.5f + u(rng), timed ? &t : nullptr);
    }
    return in;
}

// A plane with a dense focus, as a caustic is.
Input caustic_photons(int n, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(0.f, 1.f);
    std::normal_distribution<float> g(0.f, 0.05f);
    Input in;
    for (int i = 0; i < n; ++i) {
        csk::Vec3f const p =
            i % 3 ? csk::Vec3f{0.5f + g(rng), 0.5f + g(rng), 0.f} : csk::Vec3f{u(rng), u(rng), 0.f};
        in.add(p, 0.0f, 0.5f + u(rng), nullptr);
    }
    return in;
}

CSKDeviceDesc device_desc() {
    CSKDeviceDesc dd;
    cskDeviceDescInit(&dd);
    return dd;
}
Device new_device(CSKDeviceDesc const& dd = device_desc()) {
    return Device(cskNewDevice(&dd), cskReleaseDevice);
}
Map new_map(CSKDevice d) {
    return Map(cskNewPhotonMap(d, nullptr), cskReleasePhotonMap);
}

double stat(CSKDevice d, char const* name) {
    double v = -1.0;
    EXPECT_TRUE(cskDeviceGetStat(d, name, &v)) << name;
    return v;
}

// The input in blocks of 1000, appended last first: take() puts them in order.
Store fill(CSKDevice d, Input const& in, int64_t capacity = 0) {
    CSKDepositsDesc pd;
    cskDepositsDescInit(&pd);
    pd.record_bytes = sizeof(Payload);
    pd.timed = in.timed();
    pd.capacity = capacity;
    Store p(cskNewPhotonDeposits(d, &pd), cskReleasePhotonDeposits);
    uint32_t const n = in.size();
    for (uint32_t b = (n + 999) / 1000; b-- > 0;) {
        uint32_t const lo = 1000 * b;
        EXPECT_TRUE(cskPhotonDepositsAppend(p.get(), b, &in.headers[lo], &in.records[lo],
                                            in.timed() ? &in.times[lo] : nullptr,
                                            std::min(1000u, n - lo)));
    }
    return p;
}

CSKRadiusDesc knn(uint32_t np = 16, float max_radius = kMax) {
    CSKRadiusDesc r;
    cskRadiusDescInit(&r);
    r.knn = np;
    r.max_radius = max_radius;
    return r;
}
CSKRadiusDesc policy(CSKRadiusPolicy p) {
    CSKRadiusDesc r = knn();
    r.policy = p;
    r.r0 = 0.05f;
    r.pass = 3;
    return r;
}

CSKPhotonMapData data(CSKPhotonMap m) {
    CSKPhotonMapData d{};
    EXPECT_TRUE(cskPhotonMapGetData(m, &d));
    return d;
}

// Every build takes a larger generation than the map's last, by any step (other objects
// take theirs from the same counter); `last` becomes g.
testing::AssertionResult newer(uint32_t g, uint32_t& last) {
    uint32_t const was = std::exchange(last, g);
    if (g > was)
        return testing::AssertionSuccess();
    return testing::AssertionFailure() << "generation " << g << " after " << was;
}

csk::PhotonMapView<Payload> view(CSKPhotonMapData const& d) {
    csk::PhotonMapView<Payload> v{reinterpret_cast<csk::PhotonNode const*>(d.nodes),
                                  static_cast<Payload const*>(d.records),
                                  reinterpret_cast<csk::PhotonTime const*>(d.times), d.count};
    v.per_query = d.policy == CSK_RADIUS_PER_QUERY;
    return v;
}

csk::PhotonMapView<Payload> bounded_view(CSKPhotonMap m) {
    CSKPhotonMapData const d = data(m);
    csk::PhotonMapView<Payload> v = view(d);
    v.lo = {d.lo[0], d.lo[1], d.lo[2]};
    v.hi = {d.hi[0], d.hi[1], d.hi[2]};
    return v;
}

void expect_empty(CSKPhotonMap m) {
    CSKPhotonMapData const d = data(m);
    EXPECT_EQ(d.count, 0u);
    EXPECT_EQ(d.nodes, nullptr);
    EXPECT_EQ(d.records, nullptr);
    EXPECT_EQ(d.times, nullptr);
}

// A built map's arrays, copied.
struct Built {
    std::vector<CSKPhotonHeader> nodes;
    std::vector<Payload> records;
    std::vector<CSKPhotonTime> times;

    explicit Built(CSKPhotonMap m) {
        CSKPhotonMapData const d = data(m);
        EXPECT_EQ(d.record_bytes, sizeof(Payload));
        auto const* r = static_cast<Payload const*>(d.records);
        nodes.assign(d.nodes, d.nodes + d.count);
        records.assign(r, r + d.count);
        if (d.times)
            times.assign(d.times, d.times + d.count);
    }
    bool operator==(Built const& o) const {
        auto const same = [](auto const& a, auto const& b) {
            return a.size() == b.size() &&
                   (a.empty() || !std::memcmp(a.data(), b.data(), a.size() * sizeof(a[0])));
        };
        return same(nodes, o.nodes) && same(records, o.records) && same(times, o.times);
    }
};

uint32_t bits(float f) {
    return std::bit_cast<uint32_t>(f);
}

// Every range's node holds the widest radius in the range, the leaves' others 0.
float expect_reach(std::vector<CSKPhotonHeader> const& nodes, uint32_t lo, uint32_t hi) {
    if (lo >= hi)
        return 0.0f;
    uint32_t const mid = lo + (hi - lo) / 2;
    float r = 0.0f;
    if (hi - lo <= csk::detail::kLeaf) {
        for (uint32_t i = lo; i < hi; ++i) {
            r = std::max(r, nodes[i].radius);
            EXPECT_TRUE(i == mid || nodes[i].csk_reserved == 0.0f) << i;
        }
    } else {
        r = std::max(
            {nodes[mid].radius, expect_reach(nodes, lo, mid), expect_reach(nodes, mid + 1, hi)});
    }
    EXPECT_EQ(bits(nodes[mid].csk_reserved), bits(r)) << mid;
    return r;
}

} // namespace

// Non-finite deposits are dropped at append; the map is the one over the rest.
TEST(PhotonMap, DroppedDeposits) {
    Device d = new_device();
    Map map = new_map(d.get());
    Input in = random_input(3000, 4, true), kept;
    for (uint32_t i = 0; i < in.size(); ++i) {
        if (i % 13 == 4)
            in.headers[i].pos[i % 3] = i % 2 ? kNan : -kInf;
        if (i % 17 == 6)
            (i % 2 ? in.times[i].t : in.times[i].h) = kNan;
        if (i % 13 != 4 && i % 17 != 6) {
            kept.headers.push_back(in.headers[i]);
            kept.records.push_back(in.records[i]);
            kept.times.push_back(in.times[i]);
        }
    }
    Store p = fill(d.get(), in);
    EXPECT_EQ(cskPhotonDepositsGetCount(p.get()), int64_t(kept.size()));
    CSKRadiusDesc const r = knn();
    ASSERT_TRUE(cskPhotonMapBuild(map.get(), p.get(), &r));
    Built const dropped(map.get());
    Store q = fill(d.get(), kept);
    ASSERT_TRUE(cskPhotonMapBuild(map.get(), q.get(), &r));
    EXPECT_TRUE(dropped == Built(map.get()));
}

// The arena at one thread and at all, and host dispatchers in any order (causticskit.h,
// CSKDispatchFunction), build the same map.
TEST(PhotonMap, SameMapWhateverTheThreads) {
    // 4000 splits in tasks (kTreeTask 2^10) and copies serially (kSerialRange 2^12);
    // 300000 splits its root and level 1 by all threads (kWide 2^17).
    CSKDispatchFunction const dispatch[] = {nullptr, nullptr, csktest::pool_dispatch,
                                            csktest::reverse_dispatch, csktest::shuffle_dispatch};
    for (uint32_t n : {4000u, 40000u, 300000u})
        for (CSKRadiusDesc const& r : {knn(), policy(CSK_RADIUS_DEPOSITED),
                                       policy(CSK_RADIUS_GLOBAL), policy(CSK_RADIUS_PER_QUERY)}) {
            Input input = random_input(n, 3, r.policy == CSK_RADIUS_KNN);
            std::vector<Built> maps;
            for (int v = 0; v < 5; ++v) {
                CSKDeviceDesc dd = device_desc();
                dd.threads = v == 0 ? 1 : 0; // the TBB arena's
                dd.dispatch = dispatch[v];
                Device d = new_device(dd);
                Map map = new_map(d.get());
                Store p = fill(d.get(), input);
                ASSERT_TRUE(cskPhotonMapBuild(map.get(), p.get(), &r));
                maps.emplace_back(map.get());
            }
            for (size_t v = 1; v < maps.size(); ++v)
                EXPECT_TRUE(maps[0] == maps[v]) << n << " policy " << r.policy << " v " << v;
        }
}

// Every node splits its range at its axis's median, the wide ranges' (photon_map.cpp kWide,
// 2^17) too, whose split scatters the nodes: each deposit is still there once, with its
// record. One point repeated leaves no key between the sample's two to narrow to.
TEST(PhotonMap, WideSplitsAreMedians) {
    Input same;
    for (uint32_t i = 0; i < 140000; ++i)
        same.add({0.5f, 0.5f, 0.5f}, 0.01f, 1.0f, nullptr);
    Input const inputs[] = {random_input(300000, 41, false), same};
    Device d = new_device();
    Map map = new_map(d.get());
    for (Input const& in : inputs) {
        Store p = fill(d.get(), in);
        CSKRadiusDesc const r = policy(CSK_RADIUS_DEPOSITED);
        ASSERT_TRUE(cskPhotonMapBuild(map.get(), p.get(), &r));
        Built const b(map.get());
        ASSERT_EQ(b.nodes.size(), in.size());
        std::vector<bool> seen(in.size());
        for (uint32_t k = 0; k < in.size(); ++k) {
            uint32_t const i = b.records[k].index;
            ASSERT_FALSE(seen[i]) << k;
            seen[i] = true;
            ASSERT_EQ(std::memcmp(b.nodes[k].pos, in.headers[i].pos, sizeof(float[3])), 0) << k;
        }
        auto const check = [&](auto const& self, uint32_t lo, uint32_t hi) -> void {
            if (hi - lo <= csk::detail::kLeaf)
                return;
            uint32_t const mid = lo + (hi - lo) / 2, axis = b.nodes[mid].csk_reserved2;
            float const key = b.nodes[mid].pos[axis];
            for (uint32_t i = lo; i < hi; ++i)
                ASSERT_TRUE(i < mid ? b.nodes[i].pos[axis] <= key : b.nodes[i].pos[axis] >= key)
                    << lo << " " << hi << " " << i;
            self(self, lo, mid);
            self(self, mid + 1, hi);
        };
        check(check, 0, in.size());
        expect_reach(b.nodes, 0, in.size());
    }
}

// A pass's deposits, read in place (pass.h Taken::index), build the map that one append of
// them builds: appends of up to 300 deposits from 8 threads into blocks of 4096, which
// span 32 MiB chunks, one append in a chunk of its own (32 MiB or more), the wide splits'
// scratch in the appends' headers (kWide 2^17 deposits or more), and runs of one
// deposit; one-deposit appends of 24 and 33 B deposits are copied into one run first.
TEST(PhotonMap, InPlaceIsTheJoinedMap) {
    struct Case {
        uint32_t n, rb;
        bool timed;
        uint32_t most, own; // deposits an append, and the own chunk's
        CSKRadiusPolicy policy;
    };
    uint32_t const wide = (1u << 17) + 4097;
    Case const cases[] = {{wide, 16, false, 300, 0, CSK_RADIUS_GLOBAL},
                          {wide, 16, false, 300, 0, CSK_RADIUS_DEPOSITED},
                          {wide, 16, false, 300, 0, CSK_RADIUS_PER_QUERY},
                          {wide, 16, true, 300, 0, CSK_RADIUS_KNN},
                          {wide, 16, false, 1, 0, CSK_RADIUS_DEPOSITED},
                          {wide, 0, false, 1, 0, CSK_RADIUS_GLOBAL},
                          {wide, 1, true, 1, 0, CSK_RADIUS_KNN},
                          {150000, 456, false, 300, 70000, CSK_RADIUS_GLOBAL},
                          {150000, 456, false, 300, 70000, CSK_RADIUS_KNN}};
    for (Case const& c : cases) {
        SCOPED_TRACE(testing::Message() << "n " << c.n << " rb " << c.rb << " timed " << c.timed
                                        << " most " << c.most << " policy " << c.policy);
        Input const in = random_input(c.n, c.n + c.rb, c.timed);
        std::vector<uint8_t> records(std::size_t{c.n} * c.rb);
        for (std::size_t i = 0; i < records.size(); ++i)
            records[i] = static_cast<uint8_t>(i * 2654435761u >> 24);
        auto const append = [&](CSKPhotonDeposits p, uint32_t block, uint32_t i, uint32_t m) {
            return cskPhotonDepositsAppend(p, block, &in.headers[i],
                                           c.rb ? &records[std::size_t{i} * c.rb] : nullptr,
                                           c.timed ? &in.times[i] : nullptr, m);
        };
        std::vector<uint32_t> starts; // block b's deposits: [starts[b], starts[b + 1])
        for (uint32_t i = 0; i < c.n; i += starts.size() == 2 && c.own ? c.own : 4096)
            starts.push_back(i);
        starts.push_back(c.n);
        Device d = new_device();
        CSKDepositsDesc pd;
        cskDepositsDescInit(&pd);
        pd.record_bytes = c.rb;
        pd.timed = c.timed;
        CSKRadiusDesc const r = policy(c.policy);
        std::vector<uint8_t> joined;
        for (bool one : {true, false}) {
            Store p(cskNewPhotonDeposits(d.get(), &pd), cskReleasePhotonDeposits);
            if (one) {
                ASSERT_TRUE(append(p.get(), 0, 0, c.n));
            } else {
                std::atomic<uint32_t> next{0};
                std::vector<std::thread> ts;
                for (uint32_t t = 0; t < 8; ++t)
                    ts.emplace_back([&] {
                        for (uint32_t b; (b = next++) + 1 < starts.size();) {
                            std::mt19937 rng(b);
                            for (uint32_t i = starts[b], m; i < starts[b + 1]; i += m) {
                                m = b == 1 && c.own ? c.own : 1 + uint32_t(rng()) % c.most;
                                m = std::min(m, starts[b + 1] - i);
                                EXPECT_TRUE(append(p.get(), b, i, m));
                            }
                        }
                    });
                for (auto& t : ts)
                    t.join();
            }
            Map map = new_map(d.get());
            ASSERT_TRUE(cskPhotonMapBuild(map.get(), p.get(), &r));
            CSKPhotonMapData const m = data(map.get());
            ASSERT_EQ(m.count, c.n);
            std::vector<uint8_t> bytes(reinterpret_cast<uint8_t const*>(m.nodes),
                                       reinterpret_cast<uint8_t const*>(m.nodes + m.count));
            bytes.insert(bytes.end(), static_cast<uint8_t const*>(m.records),
                         static_cast<uint8_t const*>(m.records) + std::size_t{m.count} * c.rb);
            if (m.times)
                bytes.insert(bytes.end(), reinterpret_cast<uint8_t const*>(m.times),
                             reinterpret_cast<uint8_t const*>(m.times + m.count));
            if (one)
                joined = std::move(bytes);
            else
                EXPECT_TRUE(bytes == joined);
        }
    }
}

// A build below the tree's task grain (photon_map.cpp kTreeTask, 2^10) and kSerialRange (2^12) runs
// on the calling thread and hands the device's tasks nothing, so it wakes no worker;
// "device.dispatches" counts the dispatcher's calls.
TEST(PhotonMap, SmallBuildsRunOnTheCallingThread) {
    struct Count {
        std::atomic<uint32_t> tasks{0}, calls{0};
    } count;
    CSKDeviceDesc dd = device_desc();
    dd.dispatch = [](void* u, uint32_t n, CSKTaskFunction task, void* task_user) {
        auto& c = *static_cast<Count*>(u);
        c.tasks += n;
        ++c.calls;
        csktest::pool_dispatch(nullptr, n, task, task_user);
    };
    dd.dispatch_user = &count;
    Device d = new_device(dd);
    Map map = new_map(d.get());
    for (uint32_t n : {(1u << 10) - 1, (1u << 12) - 1, 40000u})
        for (CSKRadiusPolicy p : {CSK_RADIUS_GLOBAL, CSK_RADIUS_PER_QUERY, CSK_RADIUS_DEPOSITED}) {
            count.tasks = 0;
            Store pass = fill(d.get(), random_input(n, 7, false));
            CSKRadiusDesc const r = policy(p);
            ASSERT_TRUE(cskPhotonMapBuild(map.get(), pass.get(), &r));
            EXPECT_EQ(count.tasks > 0, n >= 1u << 10) << n << " policy " << p;
            EXPECT_EQ(stat(d.get(), "device.dispatches"), count.calls) << n << " policy " << p;
        }
}

// The wide split (photon_map.cpp kWideLevels) stays at the tree's top two levels: below
// them a level is one dispatch, however many wide ranges it has, so a map twice the size,
// a level deeper, dispatches once more, give or take the top's rounds (3 dispatches each),
// which depend on the deposits (+7 at most over 24 seeds). Unbounded, 2^20 splits 8 more
// ranges by all threads than 2^19, each with a bounds pass and a round at least: about 32
// more (38-41 here). The bound lies between, whatever the data.
TEST(PhotonMap, WideSplitsStayAtTheTopLevels) {
    for (uint32_t seed : {1u, 8u, 43u}) {
        double made[2];
        for (uint32_t k = 0; k < 2; ++k) {
            Device d = new_device();
            Map map = new_map(d.get());
            Store p = fill(d.get(), random_input((1u << 19) << k, seed, false));
            CSKRadiusDesc const r = policy(CSK_RADIUS_DEPOSITED);
            double const before = stat(d.get(), "device.dispatches");
            ASSERT_TRUE(cskPhotonMapBuild(map.get(), p.get(), &r));
            made[k] = stat(d.get(), "device.dispatches") - before;
        }
        EXPECT_LE(made[1], made[0] + 16) << "seed " << seed;
    }
}

// The knn + 1 nearest count the deposit itself.
TEST(PhotonMap, KnnRadiusIsTheKnnthNeighbour) {
    Device d = new_device();
    Map map = new_map(d.get());
    for (uint32_t np : {1u, 5u, 16u, 40u})
        for (float cap : {kMax, 0.03f})
            for (uint32_t n : {30u, 3000u}) {
                SCOPED_TRACE(testing::Message() << "knn " << np << " cap " << cap << " n " << n);
                Store p = fill(d.get(), random_input(n, np, false));
                CSKRadiusDesc const r = knn(np, cap);
                ASSERT_TRUE(cskPhotonMapBuild(map.get(), p.get(), &r));
                Built const b(map.get());
                for (uint32_t i = 0; i < n; i += 7) {
                    std::vector<float> d2;
                    for (CSKPhotonHeader const& h : b.nodes)
                        d2.push_back(length_squared(pos(h) - pos(b.nodes[i])));
                    float r2 = cap * cap;
                    if (np < n) {
                        std::nth_element(d2.begin(), d2.begin() + np, d2.end());
                        r2 = std::min(d2[np], r2);
                    }
                    EXPECT_EQ(bits(b.nodes[i].radius), bits(std::sqrt(r2))) << i;
                }
            }
}

// Each deposit's radius and h against brute force of knn.h's rule [CJ02 7.1; Sil86 2.10]: of a
// timed one's N = max(2 Np, cube root of the timed count) + 1 nearest timed deposits within
// max_radius, itself included, the Np + 1 nearest in time (then in distance) among their images
// about its time; r reaches the farthest of those, and h is the last's time difference, at most
// 1. Any other, or one finding fewer than Np + 1: Knn's radius over all deposits, and h = 1.
// Positions are untied, so the walk's order does not matter; half the times step by 1/8.
TEST(PhotonMap, TimeWidthsAreBruteForce) {
    Device d = new_device();
    Map map = new_map(d.get());
    std::mt19937 rng(3);
    std::uniform_real_distribution<float> u(0.f, 1.f);
    for (uint32_t np : {4u, 16u})
        for (float cap : {kMax, 0.15f}) {
            SCOPED_TRACE(testing::Message() << "knn " << np << " cap " << cap);
            Input in;
            for (uint32_t i = 0; i < 2000; ++i) {
                float const t0 = i % 2 ? u(rng) : (static_cast<float>(rng() % 8) + 0.5f) / 8.0f;
                CSKPhotonTime const t{t0, i % 3 ? 0.0f : 1.0f};
                in.add({u(rng), u(rng), u(rng)}, 0.01f, 1.0f, &t);
            }
            Store p = fill(d.get(), in);
            CSKRadiusDesc const r = knn(np, cap);
            ASSERT_TRUE(cskPhotonMapBuild(map.get(), p.get(), &r));
            Built const b(map.get());
            auto const timed = [&](uint32_t j) { return in.times[b.records[j].index].h < 1.0f; };
            uint32_t n_timed = 0;
            for (uint32_t j = 0; j < b.nodes.size(); ++j)
                n_timed += timed(j);
            std::size_t const N =
                std::max<std::size_t>(2 * np,
                                      static_cast<std::size_t>(std::cbrt(double(n_timed)))) +
                1;
            for (uint32_t i = 0; i < b.nodes.size(); i += 7) {
                std::vector<std::pair<float, float>> nb; // d2, t
                for (uint32_t j = 0; j < b.nodes.size(); ++j) {
                    float const d2 = length_squared(pos(b.nodes[j]) - pos(b.nodes[i]));
                    if (timed(i) && timed(j) && d2 < cap * cap)
                        nb.push_back({d2, b.times[j].t});
                }
                std::sort(nb.begin(), nb.end());
                nb.resize(std::min(nb.size(), N));
                if (nb.size() < np + 1) {
                    EXPECT_EQ(b.times[i].h, 1.0f) << i;
                    std::vector<float> all;
                    for (CSKPhotonHeader const& h : b.nodes)
                        all.push_back(length_squared(pos(h) - pos(b.nodes[i])));
                    std::nth_element(all.begin(), all.begin() + np, all.end());
                    float const r2 = std::min(all[np], cap * cap);
                    EXPECT_EQ(bits(b.nodes[i].radius), bits(std::sqrt(r2))) << i;
                    continue;
                }
                float const ti = b.times[i].t;
                std::vector<std::pair<float, float>> images; // dt, d2
                for (auto const& [d2, t] : nb)
                    for (float const dt : {std::abs(t - ti), t + ti, 2.0f - t - ti})
                        images.push_back({dt, d2});
                std::sort(images.begin(), images.end());
                images.resize(np + 1);
                float r2 = 0.0f;
                for (auto const& im : images)
                    r2 = std::max(r2, im.second);
                EXPECT_EQ(bits(b.nodes[i].radius), bits(std::sqrt(r2))) << i;
                EXPECT_EQ(bits(b.times[i].h), bits(std::min(images.back().first, 1.0f))) << i;
            }
        }
}

// A CPU map's knn_device is a GPU device or none.
TEST(PhotonMap, KnnDeviceIsAGpuDeviceOrNone) {
    Device d = new_device();
    CSKPhotonMapDesc md;
    cskPhotonMapDescInit(&md);
    md.knn_device = d.get();
    EXPECT_EQ(cskNewPhotonMap(d.get(), &md), nullptr);
    char const* m = nullptr;
    EXPECT_EQ(cskDeviceGetError(d.get(), &m), CSK_ERROR_INVALID_ARGUMENT);
    EXPECT_NE(std::string(m).find("not a GPU device"), std::string::npos) << m;
}

// Through the gather, every policy finds what brute force finds, with its weight.
TEST(PhotonMap, GatherIsBruteForce) {
    Device d = new_device();
    Map map = new_map(d.get());
    Input const timed = random_input(3000, 21, true);
    Input untimed = timed;
    untimed.times.clear();
    std::pair<Input const*, CSKRadiusDesc> const builds[] = {
        {&timed, knn()},
        {&untimed, knn(4, 0.02f)},
        {&untimed, policy(CSK_RADIUS_GLOBAL)},
        {&untimed, policy(CSK_RADIUS_PER_QUERY)},
        {&untimed, policy(CSK_RADIUS_DEPOSITED)}};
    for (auto const& [in, r] : builds) {
        SCOPED_TRACE(testing::Message() << "policy " << r.policy << " timed " << in->timed());
        Store p = fill(d.get(), *in);
        ASSERT_TRUE(cskPhotonMapBuild(map.get(), p.get(), &r));
        Built const b(map.get());
        expect_reach(b.nodes, 0, in->size());
        for (uint32_t k = 0; k < in->size(); ++k) {
            float const own = in->headers[b.records[k].index].radius;
            float const want = r.policy == CSK_RADIUS_GLOBAL
                                   ? csk::radius::global(r.r0, r.alpha, r.pass, 2)
                               : r.policy == CSK_RADIUS_PER_QUERY ? kInf
                               : r.policy == CSK_RADIUS_DEPOSITED ? own
                                                                  : b.nodes[k].radius;
            ASSERT_EQ(bits(b.nodes[k].radius), bits(want)) << k;
        }

        std::mt19937 rng(5);
        std::uniform_real_distribution<float> u(0.f, 1.f);
        csk::PhotonMapView<Payload> const v = bounded_view(map.get());
        for (int q = 0; q < 200; ++q) {
            csk::Query x;
            x.x = q % 2 ? pos(b.nodes[rng() % b.nodes.size()]) : csk::Vec3f{u(rng), u(rng), u(rng)};
            float const radii[] = {0.0f, 0.004f, 0.03f, 1.0f};
            x.r = radii[q % 4];
            x.time = q % 3 ? -1.0f : u(rng);
            csk::Kernel const k = q % 5 ? csk::Kernel::Cone : csk::Kernel::Uniform;
            std::vector<std::pair<uint32_t, float>> got;
            csk::gather(v, x, k, [&](uint32_t i, float w) { got.push_back({i, w}); });
            std::sort(got.begin(), got.end());
            ASSERT_EQ(got, csktest::brute_gather(v.nodes, v.times, v.n, x, k)) << q;
        }
    }
}

// SPPM's two styles find brute force's pairs: classic, each photon's point query (q.r = 0)
// over the visible points, Deposited at their pixels' radii [HJ09; pbrt-v3 16.2]; photon
// storing, each visible point's ball query (q.r, its radius) over the photons, PerQuery
// [HOJ08 3.1]. One side is built and the other queries it [Havran et al. 2005 sec. 4];
// both test d^2 < r^2, d's sign aside, and weigh by the same r.
TEST(PhotonMap, StylesFindTheSamePairs) {
    Input const vps = random_input(3000, 31, false), photons = random_input(5000, 32, false);
    auto const radius = [&](uint32_t v) { // 0.005 to 0.35
        return vps.headers[v].radius * (v % 7 ? 1.0f : 10.0f);
    };
    csk::Device dev(csk::DeviceDesc::defaults());
    auto const build = [&](Input const& in, bool deposited) {
        csk::PhotonDeposits<uint32_t> pass(dev);
        auto block = pass.block(0);
        for (uint32_t i = 0; i < in.size(); ++i)
            block.push({pos(in.headers[i]), deposited ? radius(i) : 0.0f}, i);
        block.flush();
        csk::PhotonMap map(dev);
        EXPECT_TRUE(
            map.build(pass, deposited ? csk::Radius::deposited() : csk::Radius::per_query()));
        return map;
    };
    csk::PhotonMap const vp_map = build(vps, true), photon_map = build(photons, false);
    auto const vp_view = vp_map.view<uint32_t>();
    auto const photon_view = photon_map.view<uint32_t>();
    ASSERT_EQ(vp_view.n, vps.size());
    ASSERT_EQ(photon_view.n, photons.size());

    using Pair = std::tuple<uint32_t, uint32_t, float>; // visible point, photon, weight
    std::vector<Pair> brute, classic, storing;
    for (uint32_t v = 0; v < vps.size(); ++v)
        for (uint32_t p = 0; p < photons.size(); ++p) {
            float const r = radius(v);
            if (length_squared(pos(photons.headers[p]) - pos(vps.headers[v])) < r * r)
                brute.push_back({v, p, csk::kernel(csk::Kernel::Uniform, 1.0f, 0.0f, r)});
        }
    for (uint32_t p = 0; p < photons.size(); ++p) {
        csk::Query q;
        q.x = pos(photons.headers[p]);
        csk::gather(vp_view, q, csk::Kernel::Uniform,
                    [&](uint32_t i, float w) { classic.push_back({vp_view[i], p, w}); });
    }
    for (uint32_t v = 0; v < vps.size(); ++v) {
        csk::Query q;
        q.x = pos(vps.headers[v]);
        q.r = radius(v);
        csk::gather(photon_view, q, csk::Kernel::Uniform,
                    [&](uint32_t i, float w) { storing.push_back({v, photon_view[i], w}); });
    }
    std::sort(classic.begin(), classic.end());
    std::sort(storing.begin(), storing.end());
    EXPECT_GT(brute.size(), 10000u);
    EXPECT_EQ(classic, brute);
    EXPECT_EQ(storing, brute);
}

// The nodes split above the serial depth hold the widest radii, so their reach is their own.
TEST(PhotonMap, ReachAboveTheSerialDepth) {
    Device d = new_device();
    Map map = new_map(d.get());
    CSKRadiusDesc const r = policy(CSK_RADIUS_DEPOSITED);
    Input in = random_input(70000, 12, false);
    Store p = fill(d.get(), in);
    ASSERT_TRUE(cskPhotonMapBuild(map.get(), p.get(), &r));
    Built const first(map.get());
    for (uint32_t k : {35000u, 17500u, 52500u, 8750u, 26250u, 43750u, 61250u}) // levels 0-2
        in.headers[first.records[k].index].radius = 1.0f + float(k);
    p = fill(d.get(), in);
    ASSERT_TRUE(cskPhotonMapBuild(map.get(), p.get(), &r));
    Built const b(map.get());
    EXPECT_EQ(b.nodes[35000].csk_reserved, 61251.0f);
    expect_reach(b.nodes, 0, in.size());
}

// The single pick, over its draws, is the gather, every photon's kernel summed.
TEST(PhotonMap, PickAveragesToTheGather) {
    Device d = new_device();
    Map map = new_map(d.get());
    Store p = fill(d.get(), caustic_photons(5000, 5));
    CSKRadiusDesc const r = knn(16, 10.f);
    ASSERT_TRUE(cskPhotonMapBuild(map.get(), p.get(), &r));
    csk::PhotonMapView<Payload> const m = view(data(map.get()));
    // Without a candidate test, and with one rejecting half the focus's photons before they
    // enter the pick or the sum.
    for (bool const reject : {true, false})
        for (float r_g : {0.f, 0.004f, 0.03f}) {
            auto const accept = [&](uint32_t i) { return !reject || m[i].index % 3 != 1; };
            csk::Query q;
            q.x = {0.52f, 0.49f, 0.f};
            q.r = r_g;
            double full = 0.0;
            csk::gather(
                m, q, csk::Kernel::Cone,
                [&](uint32_t i, float w) {
                    EXPECT_TRUE(accept(i));
                    full += double(m[i].flux.x * w);
                },
                accept);
            double brute = 0.0;
            for (uint32_t j = 0; j < m.n; ++j) {
                float const rr = csk::kernel_radius(m.nodes[j].radius, r_g);
                float const dist = length(m.nodes[j].pos - q.x);
                if (dist < rr && accept(j))
                    brute +=
                        double(m[j].flux.x * 3.f * (1.f - dist / rr) / (csk::pi<float> * rr * rr));
            }
            EXPECT_NEAR(full, brute, 1e-5 * brute) << "r_g " << r_g << " reject " << reject;
            double mc = 0.0;
            int const S = 100000;
            for (int s = 0; s < S; ++s) {
                q.u = (static_cast<float>(s) + 0.5f) / static_cast<float>(S);
                csk::Picked const pk = csk::pick(
                    m, q, csk::Kernel::Cone, [&](uint32_t i) { return kLum(m[i].flux); }, accept);
                if (pk) {
                    ASSERT_TRUE(accept(pk.index));
                    mc += double(m[pk.index].flux.x * pk.scale);
                }
            }
            EXPECT_NEAR(mc / S, full, 1e-3 * full) << "r_g " << r_g << " reject " << reject;
        }
}

// CK20 6.1 picks in proportion to energy / r^2, the Uniform kernel's weight, and estimates with a
// smooth kernel, here by the Cone over Uniform ratio at the pick; Kernel::Cone picks in
// proportion to the Cone's weight itself. Over RGB photons both average to the Cone's gather, and
// the Cone's pick has the lower variance.
TEST(PhotonMap, TheConesPickHasLessVarianceThanCK20s) {
    Device d = new_device();
    Map map = new_map(d.get());
    Store p = fill(d.get(), caustic_photons(5000, 5));
    CSKRadiusDesc const r = knn(16, 10.f);
    ASSERT_TRUE(cskPhotonMapBuild(map.get(), p.get(), &r));
    csk::PhotonMapView<Payload> const m = view(data(map.get()));
    // Colours of their own: under grey flux the Cone's pick is its gather at every u.
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> c(0.05f, 1.f);
    std::vector<csk::Vec3f> rgb(m.n);
    for (uint32_t i = 0; i < m.n; ++i)
        rgb[i] = m[i].flux.x * csk::Vec3f{c(rng), c(rng), c(rng)};
    auto const lum = [&](uint32_t i) { return kLum(rgb[i]); };
    // The focus, its flank and the sparse plane at the photons' own radii, and the first two
    // clipped, as at a pixel footprint, to radii that still hold photons.
    struct Case {
        csk::Vec3f x;
        float r_g;
    };
    for (Case const cs : {Case{{0.52f, 0.49f, 0.f}, 0.f}, Case{{0.52f, 0.49f, 0.f}, 0.004f},
                          Case{{0.6f, 0.45f, 0.f}, 0.f}, Case{{0.6f, 0.45f, 0.f}, 0.01f},
                          Case{{0.2f, 0.8f, 0.f}, 0.f}}) {
        csk::Query q;
        q.x = cs.x;
        q.r = cs.r_g;
        double full[3] = {};
        int found = 0;
        csk::gather(m, q, csk::Kernel::Cone, [&](uint32_t i, float w) {
            ++found;
            for (int ch = 0; ch < 3; ++ch)
                full[ch] += double(w * rgb[i][ch]);
        });
        double var[2] = {};
        for (int ck20 = 0; ck20 < 2; ++ck20) {
            double mean[3] = {}, sq[3] = {};
            int const S = 100000;
            for (int s = 0; s < S; ++s) {
                q.u = (static_cast<float>(s) + 0.5f) / static_cast<float>(S);
                csk::Picked const pk =
                    csk::pick(m, q, ck20 ? csk::Kernel::Uniform : csk::Kernel::Cone, lum);
                ASSERT_TRUE(pk);
                float f = pk.scale;
                if (ck20) {
                    float const d2 = length_squared(m.nodes[pk.index].pos - q.x);
                    float const rr = csk::kernel_radius(m.nodes[pk.index].radius, q.r);
                    f *= csk::kernel(csk::Kernel::Cone, 1.f, d2, rr) /
                         csk::kernel(csk::Kernel::Uniform, 1.f, d2, rr);
                }
                for (int ch = 0; ch < 3; ++ch) {
                    double const e = double(rgb[pk.index][ch] * f);
                    mean[ch] += e / S;
                    sq[ch] += e * e / S;
                }
            }
            for (int ch = 0; ch < 3; ++ch) {
                EXPECT_NEAR(mean[ch], full[ch], 1e-3 * full[ch]) << ck20 << " " << ch;
                var[ck20] += sq[ch] - mean[ch] * mean[ch];
            }
        }
        EXPECT_LT(var[0], var[1]) << "x " << cs.x.x << " r_g " << cs.r_g;
        std::printf("x (%.2f, %.2f) r_g %.3f, %d photons: variance Cone / CK20 %.3f\n",
                    double(cs.x.x), double(cs.x.y), double(cs.r_g), found, var[0] / var[1]);
    }
}

namespace {

using Pairs = std::vector<std::pair<uint32_t, float>>;

// A PerQuery map, where a query's radius sets how many photons it finds.
Map per_query_map(CSKDevice d) {
    Map map = new_map(d);
    Store p = fill(d, random_input(3000, 41, false));
    CSKRadiusDesc const r = policy(CSK_RADIUS_PER_QUERY);
    EXPECT_TRUE(cskPhotonMapBuild(map.get(), p.get(), &r));
    return map;
}

Pairs gathered(csk::PhotonMapView<Payload> const& m, csk::Query const& q,
               csk::Kernel k = csk::Kernel::Cone) {
    Pairs v;
    csk::gather(m, q, k, [&](uint32_t i, float w) { v.push_back({i, w}); });
    return v;
}

// KList<K> over q's gather `want` counts its n photons and replays min(n, K) distinct ones at
// their weights times n / min(n, K): the gather itself for n <= K.
template <uint32_t K>
void expect_replay(csk::PhotonMapView<Payload> const& m, csk::Query const& q, uint32_t seed,
                   Pairs const& want) {
    csk::KList<K> l{seed};
    csk::gather(m, q, csk::Kernel::Cone, l);
    ASSERT_EQ(l.n, want.size());
    Pairs got;
    l.replay([&](uint32_t i, float w) { got.push_back({i, w}); });
    if (l.n <= K) {
        EXPECT_EQ(got, want);
        return;
    }
    ASSERT_EQ(got.size(), K);
    for (auto const& [i, w] : got) {
        auto const it =
            std::find_if(want.begin(), want.end(), [&](auto const& p) { return p.first == i; });
        ASSERT_NE(it, want.end());
        EXPECT_EQ(w, it->second * (static_cast<float>(l.n) / static_cast<float>(K)));
    }
    std::sort(got.begin(), got.end());
    EXPECT_EQ(std::adjacent_find(got.begin(), got.end(),
                                 [](auto const& a, auto const& b) { return a.first == b.first; }),
              got.end());
}

// Over 4096 seeds, KList<K>'s estimate has the gather's mean, within 4 standard errors (6e-5 of
// a normal, 1% over 150 checks), and keeps each photon K / n of the time, by chi-square.
template <uint32_t K>
void expect_unbiased(csk::PhotonMapView<Payload> const& m, csk::Query const& q, Pairs const& want,
                     int checks) {
    uint32_t const seeds = 4096;
    std::vector<uint32_t> at(m.n); // a photon's place in want
    double full = 0.0;
    for (uint32_t j = 0; j < want.size(); ++j) {
        at[want[j].first] = j;
        full += double(m[want[j].first].flux.x * want[j].second);
    }
    double sum = 0.0, sum2 = 0.0;
    std::vector<double> kept(want.size(), 0.0);
    for (uint32_t s = 0; s < seeds; ++s) {
        csk::KList<K> l{s};
        csk::gather(m, q, csk::Kernel::Cone, l);
        double e = 0.0;
        l.replay([&](uint32_t i, float w) {
            e += double(m[i].flux.x * w);
            ++kept[at[i]];
        });
        sum += e;
        sum2 += e * e;
    }
    double const n = double(want.size());
    EXPECT_TRUE(csktest::mean_test(sum, sum2, seeds, full, 4.0)) << "K " << K << ", n " << n;
    EXPECT_TRUE(csktest::chi2_test(kept, std::vector<double>(want.size(), seeds * K / n), 1, checks,
                                   (n - K) / (n - 1)))
        << "K " << K << ", n " << n;
}

} // namespace

// Kern et al. 2023 sec. 3.8's list as gather's visitor, for any n against K.
TEST(KList, ReplaysTheGatherUpToK) {
    Device d = new_device();
    Map const map = per_query_map(d.get());
    csk::PhotonMapView<Payload> const m = view(data(map.get()));
    std::mt19937 rng(9);
    std::uniform_real_distribution<float> u(0.f, 1.f);
    int none = 0, few = 0, many = 0;
    for (int t = 0; t < 300; ++t) {
        csk::Query q;
        q.x = t % 4 ? m.nodes[rng() % m.n].pos : csk::Vec3f{u(rng), u(rng), u(rng)};
        q.r = 0.002f * static_cast<float>(1 + t % 10);
        Pairs const want = gathered(m, q);
        none += want.empty();
        few += !want.empty() && want.size() <= 8;
        many += want.size() > 8;
        expect_replay<1>(m, q, static_cast<uint32_t>(rng()), want);
        expect_replay<3>(m, q, static_cast<uint32_t>(rng()), want);
        expect_replay<8>(m, q, static_cast<uint32_t>(rng()), want);
    }
    EXPECT_GE(none, 10);
    EXPECT_GE(few, 30);
    EXPECT_GE(many, 30);
}

// 50 queries of 20 to 200 photons, three lists each. Which photons a list keeps depends only on
// (n, K, seed), so queries of equal n repeat a chi-square, and the checks are correlated: Sidak
// over them is conservative.
TEST(KList, IsUnbiasedAndUniform) {
    int const queries = 50, checks = 3 * queries;
    Device d = new_device();
    Map const map = per_query_map(d.get());
    csk::PhotonMapView<Payload> const m = view(data(map.get()));
    std::mt19937 rng(10);
    std::uniform_real_distribution<float> u(0.f, 1.f);
    for (int found = 0; found < queries;) {
        csk::Query q;
        q.x = m.nodes[rng() % m.n].pos;
        q.r = 0.01f + 0.05f * u(rng);
        Pairs const want = gathered(m, q);
        if (want.size() < 20 || want.size() > 200)
            continue;
        ++found;
        expect_unbiased<1>(m, q, want, checks);
        expect_unbiased<3>(m, q, want, checks);
        expect_unbiased<8>(m, q, want, checks);
    }
}

// Built from an empty pass.
TEST(PhotonMap, EmptyMapFindsNothing) {
    Device d = new_device();
    Map map = new_map(d.get());
    EXPECT_EQ(data(map.get()).generation, 0u);
    Store p = fill(d.get(), Input{});
    CSKRadiusDesc const r = knn();
    ASSERT_TRUE(cskPhotonMapBuild(map.get(), p.get(), &r));
    EXPECT_GT(data(map.get()).generation, 0u);
    expect_empty(map.get());
    int visits = 0;
    csk::gather(bounded_view(map.get()), csk::Query{}, csk::Kernel::Cone,
                [&](uint32_t, float) { ++visits; });
    EXPECT_EQ(visits, 0);
    EXPECT_FALSE(csk::pick(view(data(map.get())), csk::Query{}, csk::Kernel::Cone,
                           [](uint32_t) { return 1.0f; }));
}

// Clear empties a map with no pass or radius at a new generation, a new map's too, and frees
// its bytes; a later build is a fresh map's. A null map is ignored.
TEST(PhotonMap, ClearEmptiesTheMap) {
    Device d = new_device();
    Map map = new_map(d.get());
    uint32_t generation = 0;
    cskPhotonMapClear(map.get());
    EXPECT_TRUE(newer(data(map.get()).generation, generation));
    expect_empty(map.get());
    Input const in = random_input(2000, 41, true);
    CSKRadiusDesc const r = knn();
    auto const build = [&] {
        Store p = fill(d.get(), in);
        EXPECT_TRUE(cskPhotonMapBuild(map.get(), p.get(), &r));
        EXPECT_TRUE(newer(data(map.get()).generation, generation));
        return Built(map.get());
    };
    Built const built = build();
    ASSERT_EQ(built.nodes.size(), in.size());
    EXPECT_GT(stat(d.get(), "memory.bytes"), 0.0);
    csk::Query q;
    q.x = pos(in.headers[0]);
    q.time = in.times[0].t;
    auto const visits = [&] {
        int n = 0;
        csk::gather(bounded_view(map.get()), q, csk::Kernel::Uniform,
                    [&](uint32_t, float) { ++n; });
        return n;
    };
    EXPECT_GT(visits(), 0);

    cskPhotonMapClear(map.get());
    EXPECT_TRUE(newer(data(map.get()).generation, generation));
    expect_empty(map.get());
    EXPECT_EQ(data(map.get()).record_bytes, 0u);
    EXPECT_EQ(stat(d.get(), "memory.bytes"), 0.0);
    EXPECT_GT(data(map.get()).lo[0], data(map.get()).hi[0]);
    EXPECT_EQ(visits(), 0);
    EXPECT_TRUE(build() == built);
    cskPhotonMapClear(nullptr);
}

TEST(PhotonMap, WrapperClears) {
    csk::Device dev(csk::DeviceDesc::defaults());
    csk::PhotonMap map(dev);
    {
        csk::PhotonDeposits<csk::RgbPhoton> pass(dev);
        pass.block(0).push(csk::Deposit{csk::Vec3f{0.0f, 0.0f, 0.0f}}, csk::RgbPhoton{});
        ASSERT_TRUE(map.build(pass, csk::Radius::knn(4, 1.0f)));
    }
    uint32_t generation = map.generation();
    ASSERT_EQ(map.view<csk::RgbPhoton>().n, 1u);
    map.clear();
    EXPECT_TRUE(newer(map.generation(), generation));
    EXPECT_EQ(map.size(), 0u);
    EXPECT_EQ(map.view<csk::RgbPhoton>().n, 0u);
    EXPECT_EQ(dev.stat("memory.bytes"), 0.0);
    csk::PhotonMap().clear();
}

// The documented names exist before anything counts; a failed build counts nothing but
// its pass.
char const* const kPhases[] = {"photon_map.take_seconds",    "photon_map.copy_seconds",
                               "photon_map.top_seconds",     "photon_map.bottom_seconds",
                               "photon_map.payload_seconds", "photon_map.radius_seconds",
                               "photon_map.reach_seconds"};

TEST(PhotonMap, Stats) {
    Device d = new_device();
    for (char const* name : {"memory.bytes", "device.dispatches", "deposits.failed",
                             "photon_map.deposits", "photon_map.build_seconds", "beam_map.beams",
                             "beam_map.pieces", "beam_map.build_seconds", "guide.build_seconds"})
        EXPECT_EQ(stat(d.get(), name), 0.0) << name;
    for (char const* name : kPhases)
        EXPECT_EQ(stat(d.get(), name), 0.0) << name;
    double v = 0.0;
    EXPECT_FALSE(cskDeviceGetStat(d.get(), "no.such.stat", &v));
    Map map = new_map(d.get());
    CSKRadiusDesc const r = knn();
    for (uint32_t n : {100u, 250u}) {
        Store p = fill(d.get(), random_input(n, n, false));
        ASSERT_TRUE(cskPhotonMapBuild(map.get(), p.get(), &r));
    }
    EXPECT_EQ(stat(d.get(), "photon_map.deposits"), 350.0);
    double phases = 0.0;
    for (char const* name : kPhases) {
        EXPECT_GE(stat(d.get(), name), 0.0) << name;
        phases += stat(d.get(), name);
    }
    EXPECT_NEAR(phases, stat(d.get(), "photon_map.build_seconds"), 1e-9);
    Input const in = random_input(11, 2, false);
    for (int k = 0; k < 2; ++k) {
        Store p = fill(d.get(), Input{}, 10);
        EXPECT_FALSE(
            cskPhotonDepositsAppend(p.get(), 0, in.headers.data(), in.records.data(), nullptr, 11));
        EXPECT_FALSE(
            cskPhotonDepositsAppend(p.get(), 1, in.headers.data(), in.records.data(), nullptr, 1));
        EXPECT_FALSE(cskPhotonMapBuild(map.get(), p.get(), &r));
    }
    EXPECT_EQ(stat(d.get(), "deposits.failed"), 2.0);
    EXPECT_EQ(stat(d.get(), "photon_map.deposits"), 350.0);
}

namespace {

// The input in one append and a build over it, with each reservation of the two refused in
// turn and, when res is persistent, every later one too: the map is left empty at a new generation
// and the pass taken, so the device holds nothing (cskPhotonMapBuild). The reservations refused,
// and the map then built.
std::pair<int, Built> each_build_refusal(Input const& in, CSKRadiusDesc const& r,
                                         csktest::Reservations& res) {
    CSKDeviceDesc dd = device_desc();
    Device d = new_device(res.on(dd));
    Map map = new_map(d.get());
    uint32_t generation = 0;
    int const sites = csktest::each_reservation_refusal(
        d.get(), res,
        [&] {
            CSKDepositsDesc pd;
            cskDepositsDescInit(&pd);
            pd.record_bytes = sizeof(Payload);
            pd.timed = in.timed();
            Store p(cskNewPhotonDeposits(d.get(), &pd), cskReleasePhotonDeposits);
            cskPhotonDepositsAppend(p.get(), 0, in.headers.data(), in.records.data(),
                                    in.timed() ? in.times.data() : nullptr, in.size());
            bool const ok = cskPhotonMapBuild(map.get(), p.get(), &r);
            EXPECT_TRUE(newer(data(map.get()).generation, generation));
            EXPECT_EQ(cskPhotonDepositsGetCount(p.get()), 0);
            return ok;
        },
        [&](bool ok) {
            EXPECT_FALSE(ok);
            expect_empty(map.get());
        });
    EXPECT_EQ(data(map.get()).count, in.size());
    return {sites, Built(map.get())};
}

} // namespace

TEST(PhotonMapFailure, RefusalAnywhereLeavesTheMapEmpty) {
    Input const in = random_input(5000, 9, true);
    Device d = new_device();
    Map map = new_map(d.get());
    Store p = fill(d.get(), in);
    CSKRadiusDesc const r = knn();
    ASSERT_TRUE(cskPhotonMapBuild(map.get(), p.get(), &r));
    for (bool const persistent : {false, true}) {
        SCOPED_TRACE(persistent ? "persistent" : "transient");
        csktest::Reservations res(persistent);
        auto const [sites, built] = each_build_refusal(in, knn(), res);
        // The append; the run table; the map's nodes, records, times and timed flags; and in
        // each of the 5 chunks of 1024 deposits (photon_map.cpp kChunk) a neighbour heap and two
        // time-neighbour buffers.
        EXPECT_GE(sites, 21);
        EXPECT_TRUE(built == Built(map.get()));
    }
}

// At 2^17 + 1 deposits every policy splits the top levels with every thread (photon_map.cpp
// kWide), through the wide split's reservations; Global and Deposited stand for them.
TEST(PhotonMapFailure, RefusalAnywhereInAWideBuild) {
    Input const in = random_input((1u << 17) + 1, 14, false);
    for (CSKRadiusPolicy const rp : {CSK_RADIUS_GLOBAL, CSK_RADIUS_DEPOSITED})
        for (bool const persistent : {false, true}) {
            SCOPED_TRACE(testing::Message()
                         << "policy " << rp << (persistent ? " persistent" : ""));
            csktest::Reservations res(persistent);
            // The append's, the run table's, the nodes', the root's bounds, its selection's
            // sample and counts, and the records'.
            EXPECT_GE(each_build_refusal(in, policy(rp), res).first, 7);
            for (char const* site : {"photon map: bounds", "photon map: selection sample",
                                     "photon map: selection counts"})
                EXPECT_TRUE(res.reached(site)) << site;
        }
}

// A budget the pass fits but its nodes do not; the earlier map is gone too.
TEST(PhotonMapFailure, BudgetRefusesTheNodes) {
    Input const in = random_input(5000, 10, true);
    int64_t const pass_bytes =
        in.size() * int64_t(sizeof(CSKPhotonHeader) + sizeof(Payload) + sizeof(CSKPhotonTime));
    CSKDeviceDesc dd = device_desc();
    dd.memory_budget = pass_bytes + in.size() * int64_t(sizeof(CSKPhotonHeader)) - 1;
    Device d = new_device(dd);
    Map map = new_map(d.get());
    Store small = fill(d.get(), random_input(100, 1, false));
    CSKRadiusDesc const r = knn();
    uint32_t generation = 0;
    ASSERT_TRUE(cskPhotonMapBuild(map.get(), small.get(), &r));
    EXPECT_TRUE(newer(data(map.get()).generation, generation));
    Store p = fill(d.get(), in, in.size()); // a derived capacity would leave room for the build
    EXPECT_FALSE(cskPhotonMapBuild(map.get(), p.get(), &r));
    EXPECT_EQ(cskDeviceGetError(d.get(), nullptr), CSK_ERROR_OUT_OF_MEMORY);
    EXPECT_TRUE(newer(data(map.get()).generation, generation));
    expect_empty(map.get());
    EXPECT_EQ(stat(d.get(), "memory.bytes"), 0.0);
}

// The device's bytes and their peak, as its memory callback sees them: a task's release may
// reach it after another's reservation, so the peak may exceed the device's.
struct Track {
    std::atomic<int64_t> bytes{0}, peak{0};
    static bool monitor(void* u, int64_t b, bool) {
        auto& t = *static_cast<Track*>(u);
        int64_t const now = t.bytes += b;
        for (int64_t p = t.peak; now > p && !t.peak.compare_exchange_weak(p, now);) {
        }
        return true;
    }
};

// The input with rb-byte records, one deposit an append into block 0, each held with 16 B
// (rounded to 8), or 1000 an append into blocks of their own.
bool fill_records(CSKPhotonDeposits p, Input const& in, uint32_t rb, bool one_block) {
    std::vector<uint8_t> const records(std::size_t{in.size()} * rb, 0x5a);
    uint32_t const batch = one_block ? 1 : 1000;
    bool ok = true;
    for (uint32_t i = 0; ok && i < in.size(); i += batch)
        ok = cskPhotonDepositsAppend(
            p, one_block ? 0 : i / batch, &in.headers[i], records.data() + std::size_t{i} * rb,
            in.timed() ? &in.times[i] : nullptr, std::min(batch, in.size() - i));
    return ok;
}

// A pass whose capacity the budget derives, filled to it, builds within the budget whatever its
// policy, record and blocks; refilled beside the map it built, it fails on its capacity, not on the
// budget.
TEST(PhotonMapBudget, DerivedCapacityLeavesRoomForTheBuild) {
    uint32_t const n = (1u << 13) + 1;
    for (uint32_t rb : {0u, 4u, 32u, 64u})
        for (bool timed : {false, true})
            for (CSKRadiusPolicy rp :
                 {CSK_RADIUS_KNN, CSK_RADIUS_GLOBAL, CSK_RADIUS_PER_QUERY, CSK_RADIUS_DEPOSITED})
                for (bool one_block : {true, false}) {
                    if (timed && rp != CSK_RADIUS_KNN)
                        continue;
                    SCOPED_TRACE(testing::Message()
                                 << "rb " << rb << " timed " << timed << " policy " << rp
                                 << " one block " << one_block);
                    Track track;
                    CSKDeviceDesc dd = device_desc();
                    dd.memory_budget = 3 * (24 + int64_t{rb} + (timed ? 8 : 0)) * n;
                    dd.memory = Track::monitor;
                    dd.memory_user = &track;
                    Device d = new_device(dd);
                    Map map = new_map(d.get());
                    CSKDepositsDesc pd;
                    cskDepositsDescInit(&pd);
                    pd.record_bytes = rb;
                    pd.timed = timed;
                    Store p(cskNewPhotonDeposits(d.get(), &pd), cskReleasePhotonDeposits);
                    ASSERT_EQ(cskPhotonDepositsGetCapacity(p.get()), n);
                    Input const in = random_input(n, rb, timed);
                    ASSERT_TRUE(fill_records(p.get(), in, rb, one_block));
                    CSKRadiusDesc const r = policy(rp);
                    ASSERT_TRUE(cskPhotonMapBuild(map.get(), p.get(), &r));
                    EXPECT_EQ(data(map.get()).count, n);
                    if (one_block) { // the pass, 16 B a deposit over it, and the map;
                        // read in place, the run table (pass.h Taken::index) where it fits
                        int64_t const deposit = 24 + int64_t{rb} + (timed ? 8 : 0);
                        int64_t const pass = n * ((16 + deposit + 7) / 8 * 8),
                                      table = 12 * n + 4 * ((n >> 8) + 3);
                        bool const in_place =
                            pass + table + std::max<int64_t>(deposit, 25) * n <= 3 * deposit * n;
                        EXPECT_EQ(track.peak, pass + deposit * n + (in_place ? table : 0));
                    }

                    ASSERT_TRUE(fill_records(p.get(), in, rb, one_block));
                    std::vector<uint8_t> const record(rb + 1);
                    EXPECT_FALSE(cskPhotonDepositsAppend(p.get(), n, in.headers.data(),
                                                         record.data(), in.times.data(), 1));
                    EXPECT_EQ(cskDeviceGetError(d.get(), nullptr), CSK_ERROR_CAPACITY);
                }
}

// Knn's scratch fits in what the build leaves up to knn 500, however many tasks run at once:
// at 1025 timed deposits, two tasks hold 2 knn + 1 neighbours and knn + 1 images of 8 B each
// and knn + 1 floats.
TEST(PhotonMapBudget, KnnScratchFitsUpToKnn500) {
    uint32_t const n = 1025;
    CSKDeviceDesc dd = device_desc();
    dd.memory_budget = 3 * 32 * n;
    dd.dispatch = csktest::threads_dispatch;
    Device d = new_device(dd);
    Map map = new_map(d.get());
    Input in = random_input(n, 14, true);
    for (CSKPhotonTime& time : in.times)
        time.h = 0.5f;
    CSKDepositsDesc pd;
    cskDepositsDescInit(&pd);
    pd.timed = true;
    Store p(cskNewPhotonDeposits(d.get(), &pd), cskReleasePhotonDeposits);
    ASSERT_EQ(cskPhotonDepositsGetCapacity(p.get()), n);
    ASSERT_TRUE(fill_records(p.get(), in, 0, false));
    CSKRadiusDesc const r = knn(500);
    ASSERT_TRUE(cskPhotonMapBuild(map.get(), p.get(), &r));
}

// A failed pass's failure is the build's; the pass is emptied for reuse.
TEST(PhotonMapFailure, FailedPass) {
    Device d = new_device();
    Map map = new_map(d.get());
    Input const in = random_input(11, 2, false);
    Store p = fill(d.get(), random_input(50, 3, false));
    CSKRadiusDesc const r = knn();
    uint32_t generation = 0;
    ASSERT_TRUE(cskPhotonMapBuild(map.get(), p.get(), &r));
    EXPECT_TRUE(newer(data(map.get()).generation, generation));
    p = fill(d.get(), Input{}, 10);
    EXPECT_FALSE(
        cskPhotonDepositsAppend(p.get(), 0, in.headers.data(), in.records.data(), nullptr, 11));
    EXPECT_EQ(cskDeviceGetError(d.get(), nullptr), CSK_ERROR_CAPACITY);
    EXPECT_FALSE(cskPhotonMapBuild(map.get(), p.get(), &r));
    EXPECT_EQ(cskDeviceGetError(d.get(), nullptr), CSK_ERROR_CAPACITY);
    EXPECT_TRUE(newer(data(map.get()).generation, generation));
    expect_empty(map.get());
    EXPECT_FALSE(cskPhotonDepositsHasFailed(p.get()));
    EXPECT_TRUE(
        cskPhotonDepositsAppend(p.get(), 0, in.headers.data(), in.records.data(), nullptr, 10));
    EXPECT_TRUE(cskPhotonMapBuild(map.get(), p.get(), &r));
    EXPECT_EQ(data(map.get()).count, 10u);
}

// A refused build after a good one leaves the map empty with its generation bumped, as a
// failed one does, and the pass as it was.
TEST(PhotonMapFailure, RefusedArgumentsLeaveTheMapEmpty) {
    Device d = new_device(), other = new_device();
    Map map = new_map(d.get());
    Input const in = random_input(100, 12, false);
    Store p = fill(d.get(), in), foreign = fill(other.get(), in);
    CSKRadiusDesc const good = knn();
    uint32_t generation = 0;
    auto const refused = [&](CSKPhotonDeposits pass, CSKRadiusDesc const* r) {
        Store q = fill(d.get(), in);
        ASSERT_TRUE(cskPhotonMapBuild(map.get(), q.get(), &good));
        ASSERT_EQ(data(map.get()).count, 100u);
        EXPECT_TRUE(newer(data(map.get()).generation, generation));
        EXPECT_FALSE(cskPhotonMapBuild(map.get(), pass, r));
        EXPECT_EQ(cskDeviceGetError(d.get(), nullptr), CSK_ERROR_INVALID_ARGUMENT);
        expect_empty(map.get());
        EXPECT_TRUE(newer(data(map.get()).generation, generation));
        EXPECT_EQ(cskPhotonDepositsGetCount(p.get()), 100);
    };
    CSKRadiusDesc bad = good;
    bad.size = 0;
    refused(p.get(), &bad);
    refused(p.get(), nullptr);
    refused(nullptr, &good);
    refused(foreign.get(), &good);
    bad = good;
    bad.knn = 0;
    refused(p.get(), &bad);
    bad = good;
    bad.max_radius = 0.0f;
    refused(p.get(), &bad);
    bad = policy(CSK_RADIUS_GLOBAL);
    bad.r0 = 0.0f;
    refused(p.get(), &bad);
    bad = policy(CSK_RADIUS_GLOBAL);
    bad.dims = 4;
    refused(p.get(), &bad);
    EXPECT_EQ(cskPhotonDepositsGetCount(foreign.get()), 100);
    EXPECT_TRUE(cskPhotonMapBuild(map.get(), p.get(), &good));
    EXPECT_EQ(cskPhotonDepositsGetCount(p.get()), 0);
}

// Timed deposits take Knn only: any other policy is refused before the pass is taken.
TEST(PhotonMapFailure, TimedNeedsKnn) {
    Device d = new_device();
    Map map = new_map(d.get());
    Store p = fill(d.get(), random_input(100, 6, true));
    uint32_t generation = 0;
    for (CSKRadiusPolicy pol : {CSK_RADIUS_GLOBAL, CSK_RADIUS_PER_QUERY, CSK_RADIUS_DEPOSITED}) {
        CSKRadiusDesc const r = policy(pol);
        EXPECT_FALSE(cskPhotonMapBuild(map.get(), p.get(), &r));
        EXPECT_EQ(cskDeviceGetError(d.get(), nullptr), CSK_ERROR_UNSUPPORTED);
        EXPECT_TRUE(newer(data(map.get()).generation, generation));
        expect_empty(map.get());
        EXPECT_EQ(cskPhotonDepositsGetCount(p.get()), 100);
    }
    CSKRadiusDesc const r = knn();
    EXPECT_TRUE(cskPhotonMapBuild(map.get(), p.get(), &r));
    EXPECT_EQ(data(map.get()).count, 100u);
    EXPECT_EQ(cskPhotonDepositsGetCount(p.get()), 0);
}

// A Deposited radius may be 0 (never found) or inf (the query's); NaN or negative is
// refused.
TEST(PhotonMapFailure, DepositedRadii) {
    Device d = new_device();
    Map map = new_map(d.get());
    CSKRadiusDesc const r = policy(CSK_RADIUS_DEPOSITED);
    for (float bad : {0.0f, kInf, -0.0f, -1e-30f, -kInf, kNan}) {
        Input in = random_input(500, 8, false);
        in.headers[123].radius = bad;
        Store p = fill(d.get(), in);
        bool const ok = !(bad < 0.0f) && !std::isnan(bad);
        EXPECT_EQ(cskPhotonMapBuild(map.get(), p.get(), &r), ok) << bad;
        if (ok) {
            expect_reach(Built(map.get()).nodes, 0, in.size());
        } else {
            EXPECT_EQ(cskDeviceGetError(d.get(), nullptr), CSK_ERROR_INVALID_ARGUMENT);
            expect_empty(map.get());
        }
    }
}

// An infinite radius is found by every query with a radius, and weighs 0 in a query
// without one (CSKRadiusPolicy).
TEST(PhotonMap, InfiniteRadiusNeedsAQueryRadius) {
    csk::Device dev(csk::DeviceDesc::defaults());
    csk::PhotonMap map(dev);
    for (csk::Radius const& r : {csk::Radius::deposited(), csk::Radius::knn()}) {
        csk::PhotonDeposits<csk::RgbPhoton> pass(dev);
        pass.block(0).push(csk::Deposit{csk::Vec3f{0.0f, 0.0f, 0.0f}, kInf}, csk::RgbPhoton{});
        ASSERT_TRUE(map.build(pass, r));
        csk::PhotonMapView<csk::RgbPhoton> const v = map.view<csk::RgbPhoton>();
        for (float const qr : {0.0f, 1.0f}) {
            csk::Query q;
            q.x = {0.1f, 0.0f, 0.0f};
            q.u = 0.5f;
            q.r = qr;
            int visits = 0;
            csk::gather(v, q, csk::Kernel::Cone, [&](uint32_t, float) { ++visits; });
            csk::Picked const pk =
                csk::pick(v, q, csk::Kernel::Cone, [](uint32_t) { return 1.0f; });
            EXPECT_EQ(visits, qr > 0.0f ? 1 : 0) << r.desc.policy << " r " << qr;
            EXPECT_EQ(bool(pk), qr > 0.0f) << r.desc.policy << " r " << qr;
        }
    }
}

// A deposit whose weight is not finite is not visited, and pick picks nothing where its scale
// would not be finite (non-finite values become 0). Each case first checks that what the guard
// drops overflows: (a) without FTZ, a radius whose r^2 is subnormal overflows 1 / (pi r^2); (b) in
// either mode, a Knn time width near 0 overflows the time kernel n / 2h; (c) without FTZ, two
// finite weights overflow pick's sum.
// (d) (a)'s deposit beside an ordinary one: each lookup, the pick included, takes the latter.
TEST(PhotonMap, NonFiniteWeightIsNotVisited) {
    csk::Device dev(csk::DeviceDesc::defaults());
    // q's gather and gather_ray along +z through q.x; raw counts the deposits within reach whose
    // weight is not finite.
    struct Found {
        int raw = 0, visits = 0;
        csk::Picked picked;
    };
    auto const look = [](csk::PhotonMap const& map, csk::Query const& q, csk::Kernel k) {
        csk::PhotonMapView<csk::RgbPhoton> const v = map.view<csk::RgbPhoton>();
        Found f;
        for (uint32_t i = 0; i < v.n; ++i) {
            float const r = csk::kernel_radius(v.nodes[i].radius, q.r);
            float const d2 = length_squared(v.nodes[i].pos - q.x);
            float const w = csk::kernel(k, 1.0f, d2, r) *
                            csk::time_kernel(v.times ? v.times + i : nullptr, q.time);
            f.raw += d2 < r * r && !std::isfinite(w);
        }
        csk::gather(v, q, k, [&](uint32_t, float) { ++f.visits; });
        csk::RayQuery ray;
        ray.o = q.x - csk::Vec3f{0.0f, 0.0f, 1.0f};
        ray.d = {0.0f, 0.0f, 1.0f};
        ray.time = q.time;
        csk::gather_ray(v, ray, k, [&](uint32_t, float, float) { ++f.visits; });
        f.picked = csk::pick(v, q, k, [](uint32_t) { return 1.0f; });
        return f;
    };
    // Deposits at the origin of radii r.
    auto const deposited = [&](std::vector<float> const& r) {
        csk::PhotonMap m(dev);
        csk::PhotonDeposits<csk::RgbPhoton> pass(dev);
        {
            auto block = pass.block(0);
            for (float ri : r)
                block.push(csk::Deposit{{0.0f, 0.0f, 0.0f}, ri}, csk::RgbPhoton{});
        }
        EXPECT_TRUE(m.build(pass, csk::Radius::deposited()));
        return m;
    };
    csk::PhotonMap const a = deposited({0x1.3c3c3cp-67f});
    csk::PhotonMap const d = deposited({0x1.3c3c3cp-67f, 1e-2f});
    csk::PhotonMap b(dev);
    {
        csk::PhotonDeposits<csk::RgbPhoton> pass(dev, {.timed = true});
        {
            auto block = pass.block(0);
            for (int i = 0; i < 33; ++i)
                block.push(csk::Deposit{{2e-4f * float(i % 3), 2e-4f * float(i / 3 % 3),
                                         2e-4f * float(i / 9)},
                                        1.0f},
                           csk::RgbPhoton{}, {float(i) * 1e-37f, 0.0f});
        }
        ASSERT_TRUE(b.build(pass, csk::Radius::knn()));
    }
    csk::PhotonMapView<csk::RgbPhoton> const vb = b.view<csk::RgbPhoton>();
    ASSERT_EQ(vb.n, 33u);
    for (uint32_t i = 0; i < vb.n; ++i)
        ASSERT_LT(vb.times[i].h, 1e-35f) << i;

    for (csk::Kernel const k : {csk::Kernel::Cone, csk::Kernel::Uniform}) {
        SCOPED_TRACE(testing::Message() << "kernel " << int(k));
        csk::Query q;
        q.u = 0.5f;
        Found const fa = look(a, q, k);
        EXPECT_EQ(fa.raw, 1);
        EXPECT_EQ(fa.visits, 0);
        EXPECT_FALSE(fa.picked);

        Found const fd = look(d, q, k);
        EXPECT_EQ(fd.raw, 1);
        EXPECT_EQ(fd.visits, 1 + 1);
        ASSERT_TRUE(fd.picked);
        EXPECT_EQ(d.view<csk::RgbPhoton>().nodes[fd.picked.index].radius, 1e-2f);
        EXPECT_EQ(fd.picked.scale, csk::kernel(k, 1.0f, 0.0f, 1e-2f));

        // Each weight 2.6e38: 3 / (pi r^2) for the cone, 1 / (pi r^2) for the uniform.
        float const huge = k == csk::Kernel::Cone ? 6e-20f : 3.5e-20f;
        csk::PhotonMap const c = deposited({huge, huge});
        Found const fc = look(c, q, k);
        EXPECT_EQ(fc.raw, 0);
        EXPECT_EQ(fc.visits, 2 + 2);
        float sum = 0.0f;
        csk::gather(c.view<csk::RgbPhoton>(), q, k, [&](uint32_t, float w) { sum += w; });
        EXPECT_FALSE(std::isfinite(sum));
        EXPECT_FALSE(fc.picked);

        q.x = {2e-4f, 2e-4f, 2e-4f};
        q.time = 1e-37f;
#if defined(__x86_64__) || defined(_M_X64)
        struct Csr {
            unsigned const saved = _mm_getcsr();
            ~Csr() { _mm_setcsr(saved); }
        } const csr;
        for (unsigned ftz : {0u, 1u}) {
            _mm_setcsr(ftz ? csr.saved | 0x8040u : csr.saved & ~0x8040u); // FTZ | DAZ
#else
        for (unsigned ftz : {0u}) {
#endif
            Found const fb = look(b, q, k);
            EXPECT_GT(fb.raw, 0) << "FTZ/DAZ " << ftz;
            EXPECT_EQ(fb.visits, 0) << "FTZ/DAZ " << ftz;
            EXPECT_FALSE(fb.picked) << "FTZ/DAZ " << ftz;
        }
    }
}

// ---- where a lookup starts and what it visits

namespace {

// The walk at 0.1 (include/causticskit/photon.h at abdd854).
template <class Reach2, class Visit>
void walk_v0_1(csk::PhotonNode const* nodes, uint32_t n, csk::Vec3f x, Reach2&& reach2,
               Visit&& visit) {
    struct Range {
        uint32_t lo, hi;
        csk::Vec3f off;
    };
    Range todo[2 * 32 + 2];
    int top = 0;
    if (n)
        todo[top++] = {0u, n, csk::Vec3f{0.0f, 0.0f, 0.0f}};
    while (top > 0) {
        Range const r = todo[--top];
        uint32_t const mid = r.lo + (r.hi - r.lo) / 2;
        if (!(length_squared(r.off) < reach2(mid)))
            continue;
        if (r.hi - r.lo <= csk::detail::kLeaf) {
            for (uint32_t i = r.lo; i < r.hi; ++i)
                visit(i, length_squared(nodes[i].pos - x));
            continue;
        }
        csk::PhotonNode const& p = nodes[mid];
        csk::Vec3f plane = r.off;
        plane[p.csk_axis] = x[p.csk_axis] - p.pos[p.csk_axis];
        Range const below{r.lo, mid, r.off}, above{mid + 1, r.hi, r.off};
        Range const closer = plane[p.csk_axis] < 0.0f ? below : above;
        Range further = plane[p.csk_axis] < 0.0f ? above : below;
        further.off = plane;
        if (further.lo < further.hi)
            todo[top++] = further;
        todo[top++] = {mid, mid + 1, plane};
        if (closer.lo < closer.hi)
            todo[top++] = closer;
    }
}

// A lookup's nodes over a walk(x, reach2, visit): raw, each one distance-tested;
// accepted, those inside the kernel (k = 0: gather and pick, whose radii q.r clips) or
// entering the k-nearest heap within r_max (gather_knn and the build's searches).
struct Visits {
    std::vector<uint32_t> raw, accepted;
};
template <class Walk>
Visits visits(Walk const& walk, csk::PhotonNode const* nodes, float qr, uint32_t k, float r_max) {
    Visits v;
    if (k == 0) {
        walk(
            [&](uint32_t i) {
                float const r = csk::kernel_radius(nodes[i].csk_reach, qr);
                return r * r;
            },
            [&](uint32_t i, float d2) {
                v.raw.push_back(i);
                float const r = csk::kernel_radius(nodes[i].radius, qr);
                if (d2 < r * r)
                    v.accepted.push_back(i);
            });
        return v;
    }
    std::vector<float> heap;
    float r2 = r_max * r_max;
    walk([&](uint32_t) { return r2; },
         [&](uint32_t i, float d2) {
             v.raw.push_back(i);
             if (!(d2 < r2))
                 return;
             v.accepted.push_back(i);
             if (heap.size() == k) {
                 std::pop_heap(heap.begin(), heap.end());
                 heap.pop_back();
             }
             heap.push_back(d2);
             std::push_heap(heap.begin(), heap.end());
             if (heap.size() == k)
                 r2 = heap.front();
         });
    return v;
}

bool is_subsequence(std::vector<uint32_t> const& a, std::vector<uint32_t> const& b) {
    auto j = b.begin();
    for (uint32_t x : a)
        if ((j = std::find(j, b.end(), x)) == b.end())
            return false;
        else
            ++j;
    return true;
}

// Deposits whose radii include 0 (never found) and inf (found by queries with a radius).
Input deposited_input(uint32_t n, uint32_t seed) {
    Input in = random_input(n, seed, false);
    for (uint32_t i = 0; i < n; ++i)
        in.headers[i].radius = i % 7 == 0 ? 0.0f : i % 7 == 1 ? kInf : in.headers[i].radius;
    return in;
}

// Queries inside the deposits' box, at deposits and anywhere, and outside it: just past a
// face, anywhere around it, and far.
std::vector<csk::Vec3f> queries(Input const& in, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(0.f, 1.f), around(-1.f, 2.f);
    std::vector<csk::Vec3f> qs;
    for (int q = 0; q < 160; ++q) {
        csk::Vec3f x{u(rng), u(rng), u(rng)};
        if (q % 4 == 0 && in.size())
            x = pos(in.headers[rng() % in.size()]);
        else if (q % 4 == 1)
            x = {around(rng), around(rng), around(rng)};
        else if (q % 4 == 2)
            x[q % 3] = q % 8 < 4 ? -0.01f : 1.01f;
        if (q % 40 == 3)
            x = {1e30f, -1e30f, 0.5f};
        qs.push_back(x);
    }
    return qs;
}

} // namespace

// The root box is the deposits' (lo > hi when empty), C++ views carry it, and gather, pick
// and gather_knn from it find brute force's photons inside the box and outside it (ANN
// annBoxDistance; nanoflann computeInitialDistances).
TEST(PhotonMap, RootBoxLookupsAreBruteForce) {
    Device d = new_device();
    Map map = new_map(d.get());
    uint32_t constexpr L = csk::detail::kLeaf;
    for (uint32_t n : {0u, 1u, 2u, 5u, L, L + 1, 2 * L + 1, 300u, 40000u}) {
        SCOPED_TRACE(testing::Message() << "n " << n);
        Input const in = deposited_input(n, n + 1);
        Store p = fill(d.get(), in);
        CSKRadiusDesc const r = policy(CSK_RADIUS_DEPOSITED);
        ASSERT_TRUE(cskPhotonMapBuild(map.get(), p.get(), &r));
        csk::PhotonMapView<Payload> const v = bounded_view(map.get());
        csk::Vec3f lo{kInf}, hi{-kInf};
        for (CSKPhotonHeader const& h : in.headers) {
            lo = (csk::min)(lo, pos(h));
            hi = (csk::max)(hi, pos(h));
        }
        for (int a = 0; a < 3; ++a) {
            ASSERT_EQ(bits(v.lo[a]), bits(lo[a])) << a;
            ASSERT_EQ(bits(v.hi[a]), bits(hi[a])) << a;
        }
        csk::PhotonMapView<Payload> unbounded = v;
        unbounded.lo = csk::Vec3f(-kInf);
        unbounded.hi = csk::Vec3f(kInf);

        uint32_t q = 0;
        for (csk::Vec3f const& x : queries(in, n)) {
            SCOPED_TRACE(testing::Message() << "query " << q);
            csk::Query query;
            query.x = x;
            query.u = 0.37f;
            float const radii[] = {0.0f, 0.004f, 0.03f, 1.0f};
            query.r = radii[q++ % 4];
            std::vector<std::pair<uint32_t, float>> got, want;
            csk::gather(v, query, csk::Kernel::Uniform,
                        [&](uint32_t i, float w) { got.push_back({i, w}); });
            for (uint32_t i = 0; i < n; ++i) {
                float const rr = csk::kernel_radius(v.nodes[i].radius, query.r);
                float const d2 = length_squared(v.nodes[i].pos - x);
                float const w = csk::kernel(csk::Kernel::Uniform, 1.0f, d2, rr);
                if (d2 < rr * rr && w > 0.0f)
                    want.push_back({i, w});
            }
            std::sort(got.begin(), got.end());
            ASSERT_EQ(got, want);

            auto const weight = [&](uint32_t i) { return v[i].flux.x; };
            csk::Picked const pk = csk::pick(v, query, csk::Kernel::Uniform, weight);
            csk::Picked const pk0 = csk::pick(unbounded, query, csk::Kernel::Uniform, weight);
            ASSERT_EQ(pk.index, pk0.index);
            ASSERT_EQ(bits(pk.scale), bits(pk0.scale));
            ASSERT_EQ(bool(pk), !want.empty());

            for (uint32_t k : {1u, 8u})
                for (float r_max : {kMax, 0.05f}) {
                    std::vector<float> expect;
                    for (uint32_t i = 0; i < n; ++i) {
                        float const d2 = length_squared(v.nodes[i].pos - x);
                        if (d2 < r_max * r_max)
                            expect.push_back(d2);
                    }
                    std::sort(expect.begin(), expect.end());
                    bool const full = expect.size() >= k;
                    expect.resize(std::min<size_t>(expect.size(), k));
                    std::vector<csk::HeapEntry> heap(k);
                    std::vector<float> found;
                    float const r2 =
                        csk::gather_knn(v, query, k, r_max, heap.data(),
                                        [&](uint32_t, float d2) { found.push_back(d2); });
                    std::sort(found.begin(), found.end());
                    ASSERT_EQ(found, expect) << k << " " << r_max;
                    ASSERT_EQ(bits(r2), bits(full ? expect.back() : r_max * r_max));
                }
        }
    }
    csk::Device dev(csk::DeviceDesc::defaults());
    csk::PhotonDeposits<uint32_t> pass(dev);
    auto block = pass.block(0);
    block.push({csk::Vec3f{1.0f, -2.0f, 3.0f}, 0.1f}, 0);
    block.push({csk::Vec3f{-1.0f, 2.0f, 0.5f}, 0.1f}, 1);
    block.flush();
    csk::PhotonMap m(dev);
    ASSERT_TRUE(m.build(pass, csk::Radius::deposited()));
    auto const v = m.view<uint32_t>();
    EXPECT_TRUE(v.lo == (csk::Vec3f{-1.0f, -2.0f, 0.5f}) && v.hi == (csk::Vec3f{1.0f, 2.0f, 3.0f}));
}

// gather starts from the view's box, which the results alone cannot show since the box is
// exact: with every node moved out of reach of the box, a walk from the box finds nothing,
// while one from no box finds every deposit.
TEST(PhotonMap, GatherStartsFromTheBox) {
    Device d = new_device();
    Map map = new_map(d.get());
    Input const in = random_input(300, 21, false); // radii 0.005-0.035
    Store p = fill(d.get(), in);
    CSKRadiusDesc const r = policy(CSK_RADIUS_DEPOSITED);
    ASSERT_TRUE(cskPhotonMapBuild(map.get(), p.get(), &r));
    csk::PhotonMapView<Payload> v = bounded_view(map.get());
    csk::Vec3f const x = v.hi + csk::Vec3f(0.1f);
    auto* nodes = const_cast<csk::PhotonNode*>(v.nodes);
    for (uint32_t i = 0; i < v.n; ++i)
        nodes[i].pos = x;

    csk::Query q;
    q.x = x;
    uint32_t found = 0;
    csk::gather(v, q, csk::Kernel::Uniform, [&](uint32_t, float) { ++found; });
    EXPECT_EQ(found, 0u);

    v.lo = csk::Vec3f(-kInf);
    v.hi = csk::Vec3f(kInf);
    uint32_t all = 0;
    csk::gather(v, q, csk::Kernel::Uniform, [&](uint32_t, float) { ++all; });
    EXPECT_EQ(all, v.n);
}

// A timed pass whose paths all met nothing that moves (every h = 1) is static: its map and
// lookups are the untimed pass's bits (CSKPhotonTime).
TEST(PhotonMap, StaticTimedIsUntimed) {
    Input timed = random_input(3000, 21, true);
    // A tenth on the shutter's ends, where a reflected box of width 1 is 0 at the other end.
    for (uint32_t i = 0; i < timed.size(); ++i)
        timed.times[i] = {i < 300 ? std::round(timed.times[i].t) : timed.times[i].t, 1.0f};
    Input untimed = timed;
    untimed.times.clear();
    Device d = new_device();
    Map const maps[] = {new_map(d.get()), new_map(d.get())};
    for (int m = 0; m < 2; ++m) {
        Store p = fill(d.get(), m ? untimed : timed);
        CSKRadiusDesc const r = knn();
        ASSERT_TRUE(cskPhotonMapBuild(maps[m].get(), p.get(), &r));
    }
    Built a(maps[0].get());
    ASSERT_EQ(a.times.size(), timed.size());
    for (CSKPhotonTime const& t : a.times)
        ASSERT_EQ(bits(t.h), bits(1.0f));
    a.times.clear();
    ASSERT_TRUE(a == Built(maps[1].get())); // nodes (radii, reach, axes) and records

    csk::PhotonMapView<Payload> const s = bounded_view(maps[0].get());
    csk::PhotonMapView<Payload> const u = bounded_view(maps[1].get());
    auto const weight = [&](uint32_t i) { return kLum(s[i].flux); };
    std::mt19937 rng(22);
    std::uniform_real_distribution<float> u01(0.f, 1.f);
    std::size_t visits = 0;
    for (csk::Vec3f const& x : queries(timed, 21))
        for (float r : {0.0f, 0.004f, 0.03f, 1.0f})
            for (float time : {-1.0f, 0.0f, 0.3f, 1.0f})
                for (csk::Kernel k : {csk::Kernel::Cone, csk::Kernel::Uniform}) {
                    csk::Query const q{x, u01(rng), r, time};
                    Pairs const g = gathered(s, q, k);
                    ASSERT_EQ(g, gathered(u, q, k));
                    visits += g.size();
                    csk::Picked const ps = csk::pick(s, q, k, weight);
                    csk::Picked const pu = csk::pick(u, q, k, weight);
                    ASSERT_EQ(ps.index, pu.index);
                    ASSERT_EQ(bits(ps.scale), bits(pu.scale));
                }
    EXPECT_GT(visits, 10000u);
}

// What each lookup visits against the walk at 0.1: the same accepted nodes in the same order,
// of raw visits that are a subsequence of its, for pick and gather_knn from the root box, and
// from a node with no box. gather's are its own scan's: kLeaf's accepted nodes in another order
// (WalkFindsTheSameAtAnyScan). The build's searches (knn.h's knn_radius2 and time_width) scan
// ranges of kKnnScan, fill their heaps in another order and keep the same nearest but at a tie
// at the N-th: pinned by KnnRadiusIsTheKnnthNeighbour and TimeWidthsAreBruteForce.
TEST(PhotonMap, WalkVisitsTheSameInOrder) {
    Device d = new_device();
    Map map = new_map(d.get());
    for (CSKRadiusPolicy pol : {CSK_RADIUS_KNN, CSK_RADIUS_DEPOSITED, CSK_RADIUS_PER_QUERY})
        for (uint32_t n : {csk::detail::kLeaf + 1, 300u, 40000u}) {
            SCOPED_TRACE(testing::Message() << "policy " << pol << " n " << n);
            Input const in = deposited_input(n, 3 * n + static_cast<uint32_t>(pol));
            Store p = fill(d.get(), in);
            CSKRadiusDesc const r = policy(pol);
            ASSERT_TRUE(cskPhotonMapBuild(map.get(), p.get(), &r));
            csk::PhotonMapView<Payload> const v = bounded_view(map.get());
            uint32_t q = 0;
            std::size_t raw_new = 0, raw_old = 0;
            for (csk::Vec3f const& x : queries(in, n + 7)) {
                SCOPED_TRACE(testing::Message() << "query " << q);
                float const radii[] = {0.0f, 0.004f, 0.03f, 1.0f};
                float const qr = radii[q % 4];
                uint32_t const k = q % 3 == 0 ? 0u : q % 3 == 1 ? 1u : 8u;
                float const r_max = q++ % 2 ? kMax : 0.05f;
                for (bool build : {false, true}) {
                    if (build && k == 0)
                        continue;
                    csk::Vec3f const at = build ? v.nodes[q % n].pos : x;
                    csk::Vec3f const off0 =
                        build ? csk::Vec3f(0.0f) : csk::detail::box_offset(at, v.lo, v.hi);
                    auto const now = [&](auto&& reach2, auto&& visit) {
                        csk::detail::walk(v.nodes, n, at, reach2, visit, off0);
                    };
                    auto const scan = [&](auto&& reach2, auto&& visit) {
                        csk::detail::walk<csk::detail::kGatherScan>(v.nodes, n, at, reach2, visit,
                                                                    off0);
                    };
                    auto const old = [&](auto&& reach2, auto&& visit) {
                        walk_v0_1(v.nodes, n, at, reach2, visit);
                    };
                    Visits const a = visits(now, v.nodes, qr, k, r_max);
                    Visits const b = visits(old, v.nodes, qr, k, r_max);
                    ASSERT_EQ(a.accepted, b.accepted);
                    ASSERT_TRUE(is_subsequence(a.raw, b.raw));
                    raw_new += a.raw.size();
                    raw_old += b.raw.size();
                    if (build)
                        continue;
                    // The lookups' accept tests see the walk's accepted nodes, in its order.
                    csk::Query query;
                    query.x = x;
                    query.u = 0.61f;
                    query.r = qr;
                    std::vector<uint32_t> seen;
                    auto const record = [&](uint32_t i) {
                        seen.push_back(i);
                        return true;
                    };
                    if (k == 0) {
                        // a PerQuery map's at no radius: none (PerQueryLookupsNeedAFiniteRadius)
                        bool const none = v.per_query && !(qr > 0.0f);
                        csk::gather(v, query, csk::Kernel::Cone, [](uint32_t, float) {}, record);
                        ASSERT_EQ(seen, none ? std::vector<uint32_t>{}
                                             : visits(scan, v.nodes, qr, k, r_max).accepted);
                        seen.clear();
                        csk::pick(
                            v, query, csk::Kernel::Cone, [](uint32_t) { return 1.0f; }, record);
                        ASSERT_EQ(seen, none ? std::vector<uint32_t>{} : a.accepted);
                    } else {
                        std::vector<csk::HeapEntry> heap(k);
                        csk::gather_knn(
                            v, query, k, r_max, heap.data(), [](uint32_t, float) {}, record);
                        ASSERT_EQ(seen, a.accepted);
                    }
                }
            }
            EXPECT_LE(raw_new, raw_old);
        }
}

namespace {

// The nodes a walk accepts at each Scan, sorted, against kLeaf's, whose count it returns. A
// Scan that holds the map tests every node or, past the root's reach, none: brute force.
template <uint32_t... Scan>
std::size_t expect_scans(csk::PhotonMapView<Payload> const& v, csk::Vec3f x, float qr) {
    csk::Vec3f const off0 = csk::detail::box_offset(x, v.lo, v.hi);
    auto const sorted = [&](auto const& walk) {
        Visits s = visits(walk, v.nodes, qr, 0, 0.0f);
        std::sort(s.accepted.begin(), s.accepted.end());
        return s;
    };
    Visits const leaf = sorted([&](auto&& reach2, auto&& visit) {
        csk::detail::walk(v.nodes, v.n, x, reach2, visit, off0);
    });
    auto const same = [&](uint32_t scan, auto const& walk) {
        Visits const s = sorted(walk);
        EXPECT_EQ(s.accepted, leaf.accepted) << "scan " << scan;
        EXPECT_TRUE(scan < v.n || s.raw.empty() || s.raw.size() == v.n) << "scan " << scan;
    };
    (same(Scan,
          [&](auto&& reach2, auto&& visit) {
              csk::detail::walk<Scan>(v.nodes, v.n, x, reach2, visit, off0);
          }),
     ...);
    return leaf.accepted.size();
}

} // namespace

// A walk tests a range of Scan nodes or fewer in place of descending it (photon.h): the
// accepted nodes are kLeaf's at every Scan, gather's and one that holds the whole map
// included.
TEST(PhotonMap, WalkFindsTheSameAtAnyScan) {
    Device d = new_device();
    Map map = new_map(d.get());
    std::size_t found = 0;
    for (CSKRadiusPolicy pol : {CSK_RADIUS_KNN, CSK_RADIUS_DEPOSITED, CSK_RADIUS_PER_QUERY})
        for (uint32_t n : {csk::detail::kLeaf + 1, 300u, 40000u}) {
            SCOPED_TRACE(testing::Message() << "policy " << pol << " n " << n);
            ASSERT_LT(n, 1u << 16); // the last Scan holds the map
            Input const in = deposited_input(n, 5 * n + static_cast<uint32_t>(pol));
            Store p = fill(d.get(), in);
            CSKRadiusDesc const r = policy(pol);
            ASSERT_TRUE(cskPhotonMapBuild(map.get(), p.get(), &r));
            csk::PhotonMapView<Payload> const v = bounded_view(map.get());
            uint32_t q = 0;
            for (csk::Vec3f const& x : queries(in, n + 11)) {
                SCOPED_TRACE(testing::Message() << "query " << q);
                float const radii[] = {0.0f, 0.004f, 0.03f, 1.0f};
                found += expect_scans<csk::detail::kLeaf + 1, csk::detail::kGatherScan, 32, 64,
                                      1u << 16>(
                    v, x, radii[q++ / 4 % 4]); // every kind of query at every radius
            }
        }
    EXPECT_GT(found, 100000u);
}

namespace {

// A query's lookups of m, each lookup's accept, weight and seen calls summed, and what they
// found: gather's photons, and pick's without seen and with it.
struct Calls {
    int accept = 0, weight = 0, seen = 0, credited = 0; // credited: seen at a weight not 0
    std::vector<uint32_t> found;
    csk::Picked picked, seeing;
};
template <class R> Calls lookups(csk::PhotonMapView<R> const& m, csk::Query const& q) {
    Calls c;
    auto const accept = [&](uint32_t) {
        ++c.accept;
        return true;
    };
    auto const weight = [&](uint32_t) {
        ++c.weight;
        return 1.0f;
    };
    csk::gather(m, q, csk::Kernel::Cone, [&](uint32_t i, float) { c.found.push_back(i); }, accept);
    c.picked = csk::pick(m, q, csk::Kernel::Uniform, weight, accept);
    c.seeing = csk::pick(m, q, csk::Kernel::Uniform, weight, accept, [&](uint32_t, float w) {
        ++c.seen;
        c.credited += w != 0.0f;
    });
    return c;
}

bool same_pick(csk::Picked const& a, csk::Picked const& b) {
    return a.index == b.index && bits(a.scale) == bits(b.scale);
}

} // namespace

// A PerQuery map's lookup at an r that is not finite and > 0 (0, -1, NaN, inf) returns at once: no
// accept, weight or seen call and nothing found, where a view without the flag tests every photon
// first. At a finite r > 0 each finds what that view finds, and pick picks its photon with seen
// too, which it never calls: the photons have no radius of their own. That view calls seen for
// every photon, at weight 0 at its infinite radius, so the guide loses no credit; with the flag,
// weight runs only for the photons within r.
TEST(PhotonMap, PerQueryLookupsNeedAFiniteRadius) {
    csk::Device dev(csk::DeviceDesc::defaults());
    csk::PhotonDeposits<csk::RgbPhoton> pass(dev);
    int const n = 4000;
    std::mt19937 rng(9);
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    {
        auto b = pass.block(0);
        for (int i = 0; i < n; ++i)
            b.push(csk::Deposit{{u(rng), u(rng), u(rng)}}, csk::RgbPhoton{});
    }
    csk::PhotonMap map(dev);
    ASSERT_TRUE(map.build(pass, csk::Radius::per_query()));
    csk::PhotonMapView<csk::RgbPhoton> const v = map.view<csk::RgbPhoton>();
    ASSERT_TRUE(v.per_query);
    csk::PhotonMapView<csk::RgbPhoton> every = v;
    every.per_query = false;
    for (float const r : {0.0f, -1.0f, kNan, kInf, 0.05f, 0.2f}) {
        SCOPED_TRACE(testing::Message() << "r " << r);
        csk::Query q;
        q.x = {0.5f, 0.4f, 0.6f};
        q.u = 0.3f;
        q.r = r;
        Calls const got = lookups(v, q), old = lookups(every, q);
        EXPECT_EQ(got.found, old.found);
        EXPECT_TRUE(same_pick(got.picked, old.picked));
        EXPECT_TRUE(same_pick(got.seeing, old.picked));
        EXPECT_EQ(got.seen, 0);
        EXPECT_EQ(old.seen, n);
        EXPECT_EQ(old.credited, 0);
        if (!(r > 0.0f && r < kInf)) {
            EXPECT_EQ(got.accept, 0);
            EXPECT_EQ(got.weight, 0);
            EXPECT_TRUE(old.found.empty() && !old.picked);
            EXPECT_EQ(old.accept, 3 * n);
            continue;
        }
        int within = 0;
        for (uint32_t i = 0; i < v.n; ++i)
            within += csk::length_squared(v.nodes[i].pos - q.x) < r * r;
        EXPECT_GT(within, 0);
        EXPECT_EQ(got.found.size(), static_cast<size_t>(within));
        EXPECT_TRUE(got.picked);
        EXPECT_EQ(got.weight, 2 * within);
    }
}

// Under Knn, Global and Deposited (radii 0 and inf among them) a query without a finite r > 0
// takes each photon's own radius, as before: the map's policy is reported, its view has no
// per_query flag, gather finds brute force's photons, and pick's seen sees each photon within its
// own radius.
TEST(PhotonMap, OtherPoliciesTakeTheirOwnRadiiWithoutAQueryRadius) {
    Device d = new_device();
    Map map = new_map(d.get());
    Input const in = deposited_input(3000, 23);
    std::mt19937 rng(4);
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    for (CSKRadiusDesc const& r :
         {knn(8, 0.05f), policy(CSK_RADIUS_GLOBAL), policy(CSK_RADIUS_DEPOSITED)}) {
        SCOPED_TRACE(testing::Message() << "policy " << r.policy);
        Store p = fill(d.get(), in);
        ASSERT_TRUE(cskPhotonMapBuild(map.get(), p.get(), &r));
        EXPECT_EQ(data(map.get()).policy, r.policy);
        csk::PhotonMapView<Payload> const v = bounded_view(map.get());
        EXPECT_FALSE(v.per_query);
        float const radii[] = {0.0f, -1.0f, kNan, kInf};
        size_t found = 0;
        for (int k = 0; k < 40; ++k) {
            csk::Query q;
            q.x = k % 2 ? pos(in.headers[rng() % in.size()]) : csk::Vec3f{u(rng), u(rng), u(rng)};
            q.u = u(rng);
            q.r = radii[k % 4];
            std::vector<std::pair<uint32_t, float>> got;
            csk::gather(v, q, csk::Kernel::Cone,
                        [&](uint32_t i, float w) { got.push_back({i, w}); });
            std::sort(got.begin(), got.end());
            ASSERT_EQ(got, csktest::brute_gather(v.nodes, v.times, v.n, q, csk::Kernel::Cone)) << k;
            found += got.size();
            std::vector<uint32_t> seen, want;
            csk::pick(
                v, q, csk::Kernel::Cone, [](uint32_t) { return 1.0f; }, csk::AcceptAll{},
                [&](uint32_t i, float) { seen.push_back(i); });
            std::sort(seen.begin(), seen.end());
            for (uint32_t i = 0; i < v.n; ++i) {
                float const own = v.nodes[i].radius;
                if (csk::length_squared(v.nodes[i].pos - q.x) < own * own)
                    want.push_back(i);
            }
            ASSERT_EQ(seen, want) << k;
        }
        EXPECT_GT(found, 10u);
    }
}

// ---- volume points: gather_ray

namespace {

struct RayCase {
    csk::RayQuery q;
    csk::Kernel k = csk::Kernel::Cone;
    bool odd_out = false; // accept rejects odd i
};

// Rays from inside the deposits' box, from around it and from or toward deposits, some along an
// axis with a -0 among their zeros (on the unbounded view, a corner's 0 * inf), some from a
// root-box face they parallel; segments [0, inf), [a, b) and empty [a, a); radii, kernels, times
// and accept tests drawn in turn. Every fifth grazes a deposit on a root-box face at its kernel
// radius times 1 -+ 2^-23, off the face along its normal tilted up to 0.01.
std::vector<RayCase> ray_cases(csk::PhotonMapView<Payload> const& v, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(0.f, 1.f), around(-1.f, 2.f);
    std::normal_distribution<float> g;
    auto const unit = [&] {
        csk::Vec3f const x{g(rng), g(rng), g(rng)};
        return x / length(x);
    };
    float const radii[][2] = {{0.0f, 0.0f},     {0.004f, 0.0f},   {0.03f, 0.0f}, {1.0f, 0.0f},
                              {0.002f, 0.005f}, {0.0005f, 0.01f}, {kInf, 0.0f}};
    csk::Kernel const kernels[] = {csk::Kernel::Cone, csk::Kernel::Uniform, csk::Kernel::Biweight};
    csk::Vec3f const lo = v.n ? v.lo : csk::Vec3f(0.0f),
                     size = v.n ? v.hi - v.lo : csk::Vec3f(1.0f);
    std::vector<std::pair<uint32_t, csk::Vec3f>> faces; // a deposit and its face's normal
    for (uint32_t i = 0; i < v.n; ++i)
        for (int a = 0; a < 3; ++a)
            if (v.nodes[i].pos[a] == v.lo[a] || v.nodes[i].pos[a] == v.hi[a]) {
                csk::Vec3f n(0.0f);
                n[a] = v.nodes[i].pos[a] == v.lo[a] ? -1.0f : 1.0f;
                faces.emplace_back(i, n);
            }
    std::vector<RayCase> cases(200);
    for (uint32_t c = 0; c < cases.size(); ++c) {
        csk::RayQuery& q = cases[c].q;
        csk::Vec3f const at = c % 3 == 0 ? csk::Vec3f{u(rng), u(rng), u(rng)}
                                         : csk::Vec3f{around(rng), around(rng), around(rng)};
        q.o = c % 3 == 2 && v.n ? v.nodes[rng() % v.n].pos : lo + size * at;
        if (c % 4 == 0) {
            int const a = static_cast<int>(c / 4 % 3), b = (a + 1) % 3;
            q.d = {0.0f, 0.0f, 0.0f};
            q.d[a] = c % 8 ? 1.0f : -1.0f;
            q.d[b] = -0.0f;
            if (c % 12 == 0 && v.n)
                q.o[b] = c % 24 ? v.lo[b] : v.hi[b];
        } else {
            q.d = unit();
        }
        if (c % 6 == 5 && v.n)
            q.o = q.o - q.d * (1.0f + u(rng)); // a cone meets the deposit grown
        float const ta = u(rng);
        q.t0 = c / 3 % 3 == 0 ? 0.0f : ta;
        q.t1 = c / 3 % 3 == 0 ? kInf : c / 3 % 3 == 1 ? ta + 2.0f * u(rng) : ta;
        float const* r = radii[rng() % 7];
        q.r0 = r[0];
        q.dr = r[1];
        q.time = rng() % 2 ? -1.0f : 0.3f;
        cases[c].k = kernels[rng() % 3];
        cases[c].odd_out = rng() % 2;
        if (c % 5 == 4 && !faces.empty()) {
            auto const& [j, normal] = faces[rng() % faces.size()];
            csk::Vec3f const p = cross(normal, unit()),
                             n0 = normal + p * (0.01f * u(rng) / length(p));
            csk::Vec3f const n = n0 / length(n0), d = cross(n, unit());
            q.d = d / length(d);
            q.t0 = 0.0f;
            q.t1 = kInf;
            q.r0 = 0.004f; // clips, so the deposit's radius is its box's
            q.dr = 0.0f;
            float const rj = csk::kernel_radius(v.nodes[j].radius, q.r0);
            float const s = rj * (c % 10 == 4 ? 1.0f - 0x1p-23f : 1.0f + 0x1p-23f);
            q.o = v.nodes[j].pos - q.d * (1.0f + u(rng)) + n * s;
        }
    }
    return cases;
}

// (i, t, w) as bits, sorted.
using RayHits = std::vector<std::tuple<uint32_t, uint32_t, uint32_t>>;

RayHits ray_hits(csk::PhotonMapView<Payload> const& v, RayCase const& c) {
    RayHits hits;
    auto const visit = [&](uint32_t i, float t, float w) {
        hits.emplace_back(i, bits(t), bits(w));
    };
    if (c.odd_out)
        csk::gather_ray(v, c.q, c.k, visit, [](uint32_t i) { return i % 2 == 0; });
    else
        csk::gather_ray(v, c.q, c.k, visit);
    std::sort(hits.begin(), hits.end());
    return hits;
}

} // namespace

// Every policy's gather_ray finds what brute force over Jar08's estimate finds, with the
// same t and weight, from the root box and from none; a static pass's map (h = 1) finds the
// untimed one's.
TEST(PhotonMap, RayGatherIsBruteForce) {
    Device d = new_device();
    Map map = new_map(d.get());
    Input const timed = random_input(3000, 21, true), deposited = deposited_input(3000, 22),
                small = random_input(5, 23, false), empty;
    Input untimed = timed, still = timed, far = deposited;
    untimed.times.clear();
    for (CSKPhotonTime& t : still.times)
        t.h = 1.0f;
    for (CSKPhotonHeader& h : far.headers)
        for (float& x : h.pos)
            x += 10000.0f;
    std::pair<Input const*, CSKRadiusDesc> const builds[] = {
        {&untimed, knn()},
        {&still, knn()},
        {&timed, knn()},
        {&untimed, knn(4, 0.02f)},
        {&untimed, policy(CSK_RADIUS_GLOBAL)},
        {&untimed, policy(CSK_RADIUS_PER_QUERY)},
        {&deposited, policy(CSK_RADIUS_DEPOSITED)},
        {&far, policy(CSK_RADIUS_DEPOSITED)},
        {&small, knn()},
        {&empty, knn()}};
    std::vector<RayHits> untimed_hits;
    std::size_t found = 0, misses = 0;
    for (auto const& [in, r] : builds) {
        SCOPED_TRACE(testing::Message()
                     << "policy " << r.policy << " n " << in->size() << " timed " << in->timed());
        Store p = fill(d.get(), *in);
        ASSERT_TRUE(cskPhotonMapBuild(map.get(), p.get(), &r));
        csk::PhotonMapView<Payload> const v = bounded_view(map.get());
        csk::PhotonMapView<Payload> unbounded = v;
        unbounded.lo = csk::Vec3f(-kInf);
        unbounded.hi = csk::Vec3f(kInf);
        std::vector<RayCase> const cases = ray_cases(v, 9);
        for (std::size_t c = 0; c < cases.size(); ++c) {
            SCOPED_TRACE(testing::Message() << "ray " << c);
            RayCase const& rc = cases[c];
            csk::RayQuery const& q = rc.q;
            RayHits want;
            for (uint32_t i = 0; i < v.n; ++i) {
                csk::Vec3f const x = v.nodes[i].pos - q.o;
                float const t = dot(x, q.d);
                float const rr =
                    csk::kernel_radius(v.nodes[i].radius, q.dr > 0.0f ? q.r0 + q.dr * t : q.r0);
                float const d2 = length_squared(x - q.d * t);
                if (!(t >= q.t0 && t < q.t1 && d2 < rr * rr) || (rc.odd_out && i % 2))
                    continue;
                float const w = csk::kernel(rc.k, 1.0f, d2, rr) *
                                csk::time_kernel(v.times ? v.times + i : nullptr, q.time);
                if (w > 0.0f)
                    want.emplace_back(i, bits(t), bits(w));
            }
            ASSERT_EQ(ray_hits(v, rc), want);
            ASSERT_EQ(ray_hits(unbounded, rc), want);
            found += want.size();
            misses += want.empty();
            if (in == &untimed && r.policy == CSK_RADIUS_KNN && r.knn == 16)
                untimed_hits.push_back(want);
            if (in == &still) {
                ASSERT_EQ(want, untimed_hits[c]);
            }
        }
    }
    EXPECT_GE(found, 10000u);
    EXPECT_GT(misses, 0u);
}

// The walk visits the right photons, and the estimate is right: in a stationary process of
// density rho, E[sum w] = rho (t1 - t0) along any segment whose kernels stay inside it, for
// any 2D kernel and radius rule [Jar08 eq. 20; our derivation by Campbell's theorem]. Per
// policy, kernel and query radius, a t-test over 32 maps' means of 64 rays, fixed seeds. Its
// standard errors are 1-2%, so it resolves biases of about 7%; a kernel's norm is
// Kernel.IntegratesToOneOverTheDisc's to check.
TEST(PhotonMap, RayGatherIsUnbiased) {
    csk::Device dev(csk::DeviceDesc::defaults());
    csk::PhotonMap map(dev);
    csk::Radius const policies[] = {csk::Radius::global(0.04f, 1.0f, 0), csk::Radius::knn(8, 0.08f),
                                    csk::Radius::deposited()};
    csk::Kernel const kernels[] = {csk::Kernel::Cone, csk::Kernel::Uniform, csk::Kernel::Biweight};
    float const radii[][2] = {{0.0f, 0.0f}, {0.03f, 0.0f}, {0.01f, 0.1f}};
    uint32_t const n = 16384, maps = 32, rays = 64;
    float const t0 = 0.05f, t1 = 0.2f;
    double const expect =
        n * (static_cast<double>(t1) - static_cast<double>(t0)); // the box's volume is 1
    for (csk::Radius const& pol : policies) {
        double sum[3][3] = {}, sum2[3][3] = {};
        for (uint32_t s = 0; s < maps; ++s) {
            std::mt19937 rng(s);
            std::uniform_real_distribution<float> u(0.f, 1.f);
            std::normal_distribution<float> g;
            csk::PhotonDeposits<uint32_t> pass(dev);
            auto block = pass.block(0);
            for (uint32_t i = 0; i < n; ++i)
                block.push({csk::Vec3f{u(rng), u(rng), u(rng)}, 0.02f + 0.04f * u(rng)}, i);
            block.flush();
            ASSERT_TRUE(map.build(pass, pol));
            csk::PhotonMapView<uint32_t> const v = map.view<uint32_t>();
            double mean[3][3] = {};
            for (uint32_t j = 0; j < rays; ++j) {
                // Segments within [0.2, 0.8]^3, so kernels (at most 0.08) and the Knn
                // radii's neighbourhoods stay inside the box.
                csk::RayQuery q;
                q.o = {0.4f + 0.2f * u(rng), 0.4f + 0.2f * u(rng), 0.4f + 0.2f * u(rng)};
                csk::Vec3f const x{g(rng), g(rng), g(rng)};
                q.d = x / length(x);
                q.t0 = t0;
                q.t1 = t1;
                for (int k = 0; k < 3; ++k)
                    for (int r = 0; r < 3; ++r) {
                        q.r0 = radii[r][0];
                        q.dr = radii[r][1];
                        double w = 0.0;
                        csk::gather_ray(v, q, kernels[k], [&](uint32_t, float, float wi) {
                            w += static_cast<double>(wi);
                        });
                        mean[k][r] += w / expect / rays;
                    }
            }
            for (int k = 0; k < 3; ++k)
                for (int r = 0; r < 3; ++r) {
                    sum[k][r] += mean[k][r];
                    sum2[k][r] += mean[k][r] * mean[k][r];
                }
        }
        for (int k = 0; k < 3; ++k)
            for (int r = 0; r < 3; ++r) {
                double const m = sum[k][r] / maps;
                double const se = std::sqrt((sum2[k][r] / maps - m * m) / (maps - 1));
                EXPECT_LT(std::abs(m - 1.0) / se, 4.0)
                    << "policy " << pol.desc.policy << " kernel " << k << " radius " << r << ": "
                    << m << " +- " << se;
            }
    }
}

// ---- the C++ wrapper

// A block takes its own kind's deposit, braced too, and not the other kind's.
template <class B, class D> constexpr bool kTakes = requires(B& b, D const& d) { b.push(d, {}); };
template <class B> constexpr bool kTakesBraced = requires(B& b, csk::Vec3f p) { b.push({p}, {}); };
using PhotonBlock = csk::PhotonDeposits<csk::RgbPhoton>::Block;
using BeamBlock = csk::BeamDeposits<csk::RgbBeam>::Block;
static_assert(kTakes<PhotonBlock, csk::Deposit> && kTakesBraced<PhotonBlock> &&
              !kTakes<PhotonBlock, csk::beam::Header>);
static_assert(kTakes<BeamBlock, csk::beam::Header> && kTakesBraced<BeamBlock> &&
              !kTakes<BeamBlock, csk::Deposit>);

// A block keeps its pass alive, so one that outlives the pass's handle appends to it and
// frees it last.
TEST(PhotonDeposits, BlockKeepsItsStore) {
    csk::Device dev(csk::DeviceDesc::defaults());
    csk::PhotonDeposits<csk::RgbPhoton>::Block b =
        csk::PhotonDeposits<csk::RgbPhoton>(dev).block(0);
    b.push(csk::Deposit{csk::Vec3f{0.0f, 0.0f, 0.0f}}, csk::RgbPhoton{});
    EXPECT_TRUE(b.flush());
    b.push(csk::Deposit{csk::Vec3f{1.0f, 0.0f, 0.0f}}, csk::RgbPhoton{});
    EXPECT_GT(dev.stat("memory.bytes"), 0.0);
    {
        auto const moved = std::move(b);
    }
    EXPECT_EQ(dev.stat("memory.bytes"), 0.0);

    // A block's deposits reach the pass when it is flushed or destroyed.
    csk::PhotonDeposits<csk::RgbPhoton> pass(dev);
    csk::PhotonMap map(dev);
    {
        auto block = pass.block(3);
        for (int i = 0; i < 10; ++i)
            block.push(csk::Deposit{csk::Vec3f{float(i), 0.0f, 0.0f}}, csk::RgbPhoton{});
        EXPECT_EQ(pass.count(), 0);
    }
    EXPECT_EQ(pass.count(), 10);
    ASSERT_TRUE(map.build(pass, csk::Radius::knn(4, 1.0f)));
    EXPECT_EQ(map.size(), 10u);
}

// Records as aligned as malloc gives are aligned in the map.
TEST(PhotonDeposits, RecordsKeepTheirAlignment) {
    struct alignas(std::max_align_t) Wide {
        float v[4];
    };
    csk::Device dev(csk::DeviceDesc::defaults());
    csk::PhotonDeposits<Wide> pass(dev);
    for (uint32_t b = 0; b < 3; ++b) {
        auto block = pass.block(b);
        for (int i = 0; i < 1000; ++i)
            block.push(csk::Deposit{csk::Vec3f{float(i), float(b), 0.0f}}, Wide{{float(i)}});
    }
    csk::PhotonMap map(dev);
    ASSERT_TRUE(map.build(pass, csk::Radius::knn(16, 1.0f)));
    csk::PhotonMapView<Wide> const v = map.view<Wide>();
    ASSERT_EQ(v.n, 3000u);
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(v.records) % alignof(Wide), 0u);
}

// A refused append, one reservation each (pass.cpp), fails the pass as a whole: false with the
// error set, the earlier appends' deposits kept, and every later append false
// (cskPhotonDepositsAppend).
TEST(PhotonDeposits, RefusedAppendFailsTheStore) {
    Input const in = random_input(800, 15, false);
    for (bool const persistent : {false, true}) {
        SCOPED_TRACE(persistent ? "persistent" : "transient");
        csktest::Reservations res(persistent);
        CSKDeviceDesc dd = device_desc();
        Device d = new_device(res.on(dd));
        Store p(nullptr, cskReleasePhotonDeposits);
        std::vector<bool> appended;
        int const sites = csktest::each_reservation_refusal(
            d.get(), res,
            [&] {
                CSKDepositsDesc pd;
                cskDepositsDescInit(&pd);
                pd.record_bytes = sizeof(Payload);
                p.reset(cskNewPhotonDeposits(d.get(), &pd));
                appended.clear();
                for (uint32_t b = 0; b < 8; ++b)
                    appended.push_back(cskPhotonDepositsAppend(p.get(), b, &in.headers[100 * b],
                                                               &in.records[100 * b], nullptr, 100));
                return std::count(appended.begin(), appended.end(), false) == 0;
            },
            [&](bool ok) {
                EXPECT_FALSE(ok);
                EXPECT_TRUE(cskPhotonDepositsHasFailed(p.get()));
                auto const kept =
                    std::find(appended.begin(), appended.end(), false) - appended.begin();
                EXPECT_EQ(std::count(appended.begin(), appended.end(), true), kept);
                EXPECT_EQ(cskPhotonDepositsGetCount(p.get()), 100 * kept);
                p.reset();
            });
        EXPECT_EQ(sites, 8);
    }
}

// ---- runs: a host's photons in as many builds as its memory allows

namespace {

// Photon i deposits i % 3 times on the plane z = 0 (none, once, twice), its record i.
std::vector<std::vector<csk::Vec3f>> run_photons(uint32_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(0.f, 1.f);
    std::vector<std::vector<csk::Vec3f>> photons(n);
    for (uint32_t i = 0; i < n; ++i)
        for (uint32_t k = 0; k < i % 3; ++k)
            photons[i].push_back({u(rng), u(rng), 0.0f});
    return photons;
}

// What a run did: the ranges traced and used, per query the pairs it found and the sum of
// their photons' indices, and the trace's threads left with an error.
struct Ran {
    bool ok = false;
    std::vector<std::pair<uint64_t, uint64_t>> traced, used;
    std::vector<uint64_t> m, sum;
    int erred = 0;
};

std::vector<csk::Vec3f> const kQueries = [] {
    std::vector<csk::Vec3f> q;
    for (int j = 0; j < 10; ++j)
        for (int i = 0; i < 10; ++i)
            q.push_back({0.05f + 0.1f * float(i), 0.05f + 0.1f * float(j), 0.0f});
    return q;
}();
float const kQueryRadius = 0.06f;

// A host's run: chunks of 64 photons on four threads, each chunk a block keyed by its first
// photon, and a per-query gather of every range's map. Deposited radii are `deposited`.
Ran run(csk::Device const& dev, csk::PhotonMap map, csk::PhotonDeposits<uint32_t> const& pass,
        std::vector<std::vector<csk::Vec3f>> const& photons, csk::Radius const& r,
        float deposited = kNan) {
    Ran out;
    std::atomic<int> erred{0};
    out.m.assign(kQueries.size(), 0);
    out.sum.assign(kQueries.size(), 0);
    out.ok = map.run_passes(
        pass, photons.size(), r,
        [&](uint64_t first, uint64_t last) {
            out.traced.emplace_back(first, last);
            std::atomic<uint64_t> next{first};
            std::vector<std::thread> ts;
            for (int t = 0; t < 4; ++t)
                ts.emplace_back([&] {
                    for (uint64_t b; (b = next.fetch_add(64)) < last;) {
                        auto block = pass.block(static_cast<uint32_t>(b));
                        for (uint64_t i = b; i < std::min(last, b + 64); ++i)
                            for (csk::Vec3f const& x : photons[i])
                                block.push(
                                    {x, r.desc.policy == CSK_RADIUS_DEPOSITED ? deposited : 0.0f},
                                    static_cast<uint32_t>(i));
                    }
                    erred += dev.error() != CSK_ERROR_NONE;
                });
            for (auto& t : ts)
                t.join();
        },
        [&](uint64_t first, uint64_t last) {
            out.used.emplace_back(first, last);
            csk::PhotonMapView<uint32_t> const v = map.view<uint32_t>();
            for (std::size_t q = 0; q < kQueries.size(); ++q)
                csk::gather(v, csk::Query{kQueries[q], 0.0f, kQueryRadius}, csk::Kernel::Uniform,
                            [&](uint32_t i, float) {
                                ++out.m[q];
                                out.sum[q] += v[i];
                            });
        });
    out.erred = erred;
    return out;
}

// The ranges partition [0, n) in order, each built once.
void expect_partition(Ran const& r, uint64_t n) {
    uint64_t next = 0;
    for (auto const& [first, last] : r.used) {
        EXPECT_EQ(first, next);
        EXPECT_LT(first, last);
        next = last;
    }
    EXPECT_EQ(next, n);
}

} // namespace

// Under a budget a few times too small, a run halves its range until the builds fit, finds
// the pairs brute force finds, and starts its next run at the range that fit; out of
// capacity (a capacity derived from the budget) or out of memory (an explicit one) alike.
TEST(PhotonMapRun, SplitsToTheBudget) {
    uint32_t const n = 3000;
    auto const photons = run_photons(n, 31);
    Ran want;
    want.m.assign(kQueries.size(), 0);
    want.sum.assign(kQueries.size(), 0);
    for (uint32_t i = 0; i < n; ++i)
        for (csk::Vec3f const& x : photons[i])
            for (std::size_t q = 0; q < kQueries.size(); ++q)
                if (length_squared(x - kQueries[q]) < kQueryRadius * kQueryRadius) {
                    ++want.m[q];
                    want.sum[q] += i;
                }

    for (int64_t const capacity : {int64_t{0}, std::numeric_limits<int64_t>::max()})
        for (int64_t const budget : {int64_t{0}, int64_t{3 * 28 * 700}}) {
            SCOPED_TRACE(testing::Message() << "capacity " << capacity << " budget " << budget);
            struct {
                std::mutex mutex;
                std::vector<std::pair<CSKError, CSKSeverity>> codes;
            } retried;
            csk::DeviceDesc dd;
            dd.memory_budget = budget;
            dd.error = [](void* u, CSKError code, CSKSeverity severity, char const*) {
                auto& r = *static_cast<decltype(retried)*>(u);
                std::lock_guard<std::mutex> lock(r.mutex);
                r.codes.emplace_back(code, severity);
            };
            dd.error_user = &retried;
            csk::Device const dev(dd);
            csk::PhotonDeposits<uint32_t> const pass(dev, {.capacity = capacity});
            csk::PhotonMap const map(dev);
            for (int k = 0; k < 2; ++k) {
                Ran const r = run(dev, map, pass, photons, csk::Radius::per_query());
                ASSERT_TRUE(r.ok);
                EXPECT_EQ(dev.error(), CSK_ERROR_NONE);
                EXPECT_EQ(r.erred, 0);
                expect_partition(r, n);
                EXPECT_EQ(r.m, want.m);
                EXPECT_EQ(r.sum, want.sum);
                // Retried only in the first run, and only under the budget.
                EXPECT_EQ(r.traced.size() > r.used.size(), budget && k == 0);
                if (budget)
                    EXPECT_GT(r.used.size(), 3u);
                else
                    EXPECT_EQ(r.used.size(), 1u);
            }
            EXPECT_EQ(dev.stat("memory.bytes") > 0.0, map.size() > 0); // the last range's map
            // One warning a halving, none an error: the runs succeeded.
            EXPECT_EQ(retried.codes.empty(), !budget);
            for (auto const& [code, severity] : retried.codes) {
                EXPECT_EQ(code, capacity ? CSK_ERROR_OUT_OF_MEMORY : CSK_ERROR_CAPACITY);
                EXPECT_EQ(severity, CSK_SEVERITY_WARNING);
            }
        }
    EXPECT_GT(*std::max_element(want.m.begin(), want.m.end()), 0u);
}

// A Knn radius depends on the photons stored, so a Knn run is one build over [0, n), even
// on a pass whose PerQuery runs were split: out of room it fails as a whole, with room it
// finds what one build finds.
TEST(PhotonMapRun, KnnIsOneBuild) {
    uint32_t const n = 3000;
    auto const photons = run_photons(n, 33);
    std::atomic<int> errors{0};
    csk::DeviceDesc dd;
    dd.memory_budget = 3 * 28 * 700;
    dd.error = [](void* u, CSKError, CSKSeverity severity, char const*) {
        *static_cast<std::atomic<int>*>(u) += severity == CSK_SEVERITY_ERROR;
    };
    dd.error_user = &errors;
    csk::Device dev(dd);
    csk::PhotonDeposits<uint32_t> const pass(dev,
                                             {.capacity = std::numeric_limits<int64_t>::max()});
    csk::PhotonMap const map(dev);
    ASSERT_GT(run(dev, map, pass, photons, csk::Radius::per_query()).used.size(), 1u);
    EXPECT_EQ(errors, 0);
    std::vector<std::pair<uint64_t, uint64_t>> const all{{0, n}};
    Ran r = run(dev, map, pass, photons, csk::Radius());
    EXPECT_FALSE(r.ok);
    EXPECT_EQ(dev.error(), CSK_ERROR_OUT_OF_MEMORY);
    // Not retried, so errors: the run's, and the failing append's on its thread.
    EXPECT_GE(errors, 2);
    EXPECT_EQ(r.erred, 1);
    EXPECT_EQ(r.traced, all);
    EXPECT_TRUE(r.used.empty());
    EXPECT_EQ(map.size(), 0u);

    ASSERT_TRUE(dev.set_memory_budget(0));
    r = run(dev, map, pass, photons, csk::Radius());
    ASSERT_TRUE(r.ok);
    EXPECT_EQ(r.traced, all);
    EXPECT_EQ(r.used, all);
}

// A photon whose deposits alone do not fit fails the run, as does a failure that is not a
// lack of room, which is not retried; refused arguments call neither function.
TEST(PhotonMapRun, Failures) {
    csk::Device const dev(csk::DeviceDesc::defaults());
    csk::PhotonMap const map(dev);
    auto const photons = run_photons(300, 32);
    {
        csk::PhotonDeposits<uint32_t> const pass(dev, {.capacity = 1}); // photon 2 deposits twice
        Ran const r = run(dev, map, pass, photons, csk::Radius::per_query());
        EXPECT_FALSE(r.ok);
        EXPECT_EQ(dev.error(), CSK_ERROR_CAPACITY);
        ASSERT_FALSE(r.traced.empty());
        EXPECT_EQ(r.traced.back(), std::make_pair(uint64_t{2}, uint64_t{3}));
        EXPECT_EQ(map.size(), 0u);
    }
    {
        csk::PhotonDeposits<uint32_t> const pass(dev);
        Ran const r = run(dev, map, pass, photons, csk::Radius::deposited()); // NaN radii
        EXPECT_FALSE(r.ok);
        EXPECT_EQ(dev.error(), CSK_ERROR_INVALID_ARGUMENT);
        EXPECT_EQ(r.traced.size(), 1u);
        EXPECT_TRUE(r.used.empty());
    }
    {
        Ran const r =
            run(dev, map, csk::PhotonDeposits<uint32_t>(), photons, csk::Radius::per_query());
        EXPECT_FALSE(r.ok);
        EXPECT_EQ(dev.error(), CSK_ERROR_INVALID_ARGUMENT);
        EXPECT_TRUE(r.traced.empty());
    }
    {
        csk::PhotonDeposits<uint32_t> const timed(dev, {.timed = true});
        Ran const r = run(dev, map, timed, photons, csk::Radius::per_query());
        EXPECT_FALSE(r.ok);
        EXPECT_EQ(dev.error(), CSK_ERROR_UNSUPPORTED);
        EXPECT_TRUE(r.traced.empty());
    }
    EXPECT_FALSE(cskPhotonMapRunPasses(map.get(), nullptr, nullptr, 1, nullptr, nullptr, nullptr));
    EXPECT_EQ(dev.error(), CSK_ERROR_INVALID_ARGUMENT);
}

// A trace or a use that throws ends the run as a failure: false with the error set and the
// map empty (cskPhotonMapRunPasses), and the device holds nothing once the objects are released.
// The trace throws in the second range, after the first range's map was built and used.
TEST(PhotonMapRun, ThrowingFunctionsEndTheRun) {
    auto const photons = run_photons(300, 34);
    for (bool const in_use : {false, true}) {
        SCOPED_TRACE(in_use ? "use throws" : "trace throws");
        csk::Device const dev(csk::DeviceDesc::defaults());
        {
            csk::PhotonMap map(dev);
            csk::PhotonDeposits<uint32_t> const pass(dev, {.capacity = 150}); // two ranges
            int used = 0;
            EXPECT_FALSE(map.run_passes(
                pass, photons.size(), csk::Radius::per_query(),
                [&](uint64_t first, uint64_t last) {
                    auto block = pass.block(0);
                    for (uint64_t i = first; i < last; ++i)
                        for (csk::Vec3f const& x : photons[i])
                            block.push({x, 0.0f}, static_cast<uint32_t>(i));
                    if (!in_use && first > 0)
                        throw std::runtime_error("trace");
                },
                [&](uint64_t, uint64_t) {
                    ++used;
                    if (in_use)
                        throw std::runtime_error("use");
                }));
            EXPECT_NE(dev.error(), CSK_ERROR_NONE);
            EXPECT_EQ(used, 1);
            EXPECT_EQ(map.size(), 0u);
        }
        EXPECT_EQ(dev.stat("memory.bytes"), 0.0);
    }
}

// A run with a reservation refused, and every later one when persistent (cskPhotonMapRunPasses). A
// split run retries the range over its first half: it succeeds with the pairs a run with room
// finds, the retry a warning, once, and no thread's error. A Knn run is one build and fails as
// a whole, as every run does with every later reservation refused: the map is left empty.
TEST(PhotonMapRun, RefusalAnywhere) {
    auto const photons = run_photons(1000, 35);
    for (CSKRadiusPolicy const rp :
         {CSK_RADIUS_PER_QUERY, CSK_RADIUS_GLOBAL, CSK_RADIUS_DEPOSITED, CSK_RADIUS_KNN})
        for (bool const persistent : {false, true}) {
            SCOPED_TRACE(testing::Message()
                         << "policy " << rp << (persistent ? " persistent" : ""));
            csktest::Reservations res(persistent);
            std::atomic<int> warnings{0};
            csk::DeviceDesc dd;
            dd.error = [](void* u, CSKError code, CSKSeverity severity, char const*) {
                if (severity == CSK_SEVERITY_WARNING && code == CSK_ERROR_OUT_OF_MEMORY)
                    ++*static_cast<std::atomic<int>*>(u);
            };
            dd.error_user = &warnings;
            csk::Device const dev(res.on(dd));
            csk::PhotonMap map(dev);
            csk::Radius r;
            r.desc = policy(rp);
            Ran const want = run(dev, map, csk::PhotonDeposits<uint32_t>(dev), photons, r, kInf);
            ASSERT_TRUE(want.ok);
            Ran got;
            int const sites = csktest::each_reservation_refusal(
                dev.get(), res,
                [&] {
                    warnings = 0;
                    got = run(dev, map, csk::PhotonDeposits<uint32_t>(dev), photons, r, kInf);
                    return got.ok;
                },
                [&](bool ok) {
                    EXPECT_EQ(ok, rp != CSK_RADIUS_KNN && !persistent);
                    if (ok) {
                        EXPECT_EQ(warnings, 1);
                        EXPECT_EQ(got.erred, 0);
                        EXPECT_GT(got.traced.size(), got.used.size());
                        expect_partition(got, photons.size());
                        EXPECT_EQ(got.m, want.m);
                        EXPECT_EQ(got.sum, want.sum);
                    } else {
                        EXPECT_EQ(map.size(), 0u);
                    }
                    map.clear();
                });
            // An append a chunk of 64 photons, and the build's; Knn's also its neighbour heap.
            EXPECT_GE(sites, rp == CSK_RADIUS_KNN ? 20 : 19);
        }
}
