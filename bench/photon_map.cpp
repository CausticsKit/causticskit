// Photon maps (PLAN.md 9, M1's baseline): builds by radius policy, lookups by kernel
// density, and SPPM's two library styles as pbrt-v4's fork runs them.
#include <causticskit/causticskit.hpp>

#include <algorithm>
#include <benchmark/benchmark.h>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <string>
#include <system_error>
#include <thread>
#include <tuple>
#include <type_traits>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#endif

CSK_NAMESPACE_USE

namespace {

using csk::RgbPhoton;
using csk::Vec3f;
using Clock = std::chrono::steady_clock;

float const kSceneRadius = 1.0f;                        // Knn's cap, the receiver's size
csk::Luminance const kLum{{0.2722f, 0.6741f, 0.0537f}}; // ACEScg's
constexpr uint32_t kBlock = 4096;                       // deposits a host task pushes
constexpr uint32_t kQueries = 1u << 16;
constexpr uint32_t kMaxDensity = 128;

enum Dist { kCaustic, kUniform };
char const* const kDistName[] = {"caustic", "uniform"};

enum Policy { kKnn, kGlobal, kDeposited, kTimedKnn, kPerQuery };
char const* const kPolicyName[] = {"knn", "global", "deposited", "timed_knn", "per_query"};

// The value last asked for, made from its key: benchmarks are registered in key order, so
// each is made once and only one is held.
template <class V, class... K> V const& last(K const&... key) {
    static std::mutex m;
    static std::unique_ptr<V> v;
    static std::tuple<K...> k;
    std::scoped_lock const lock(m);
    if (!v || k != std::tuple<K...>(key...)) {
        v.reset();
        v = std::make_unique<V>(key...);
        k = {key...};
    }
    return *v;
}

// A pass's deposits on a receiver, the plane z = 0. Caustic: two thirds in a focus of sigma
// 0.05 and a third uniform over the unit square; uniform, the unit square. Times as the map
// tests': a third of the paths meet nothing that moves. A payload's guide id is its deposit's
// index.
struct Deposits {
    std::vector<csk::Deposit> d;
    std::vector<RgbPhoton> rec;
    std::vector<csk::PhotonTime> t;

    Deposits(Dist dist, uint32_t n, uint32_t seed = 1) : d(n), rec(n), t(n) {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> u(0.f, 1.f);
        std::normal_distribution<float> g(0.f, 0.05f);
        for (uint32_t i = 0; i < n; ++i) {
            d[i].pos = dist == kCaustic && i % 3 ? Vec3f{0.5f + g(rng), 0.5f + g(rng), 0.f}
                                                 : Vec3f{u(rng), u(rng), 0.f};
            d[i].radius = 0.005f + 0.03f * u(rng); // Deposited's
            rec[i].dir = {0.f, 0.f, 1.f};
            rec[i].flux = {0.5f + u(rng), 0.5f + u(rng), 0.5f + u(rng)};
            rec[i].guide = i;
            rec[i].light_pdf = u(rng);
            t[i] = {u(rng), i % 3 ? 0.0f : 1.0f};
        }
    }
};

// Block b, deposits [b * size, (b + 1) * size), pushed as a host's task does.
void push_block(csk::PhotonDeposits<RgbPhoton> const& pass, Deposits const& in, bool timed,
                uint32_t b, uint32_t size) {
    auto const n = static_cast<uint32_t>(in.d.size());
    auto block = pass.block(b);
    for (uint32_t i = b * size; i < std::min(n, (b + 1) * size); ++i)
        block.push(in.d[i], in.rec[i], timed ? in.t[i] : csk::PhotonTime{});
}

void fill(csk::PhotonDeposits<RgbPhoton> const& pass, Deposits const& in, bool timed) {
    for (uint32_t b = 0; b * kBlock < in.d.size(); ++b)
        push_block(pass, in, timed, b, kBlock);
}

// Global: KZ11's alpha at its first pass; Knn: the default Np.
csk::Radius radius(Policy p) {
    if (p == kGlobal)
        return csk::Radius::global(0.01f, 2.0f / 3.0f, 0);
    if (p == kDeposited)
        return csk::Radius::deposited();
    if (p == kPerQuery)
        return csk::Radius::per_query();
    return csk::Radius::knn(16, kSceneRadius);
}

double seconds(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

// A device's builds by phase (cskDeviceGetStat) in ms, and its dispatches, per iteration.
void build_counters(benchmark::State& state, csk::Device const& dev) {
    double const n =
        static_cast<double>(std::max<benchmark::IterationCount>(state.iterations(), 1));
    for (char const* p : {"take", "copy", "top", "bottom", "payload", "radius", "reach"})
        state.counters[std::string(p) + "_ms"] =
            1e3 * dev.stat(("photon_map." + std::string(p) + "_seconds").c_str()) / n;
    state.counters["dispatches"] = dev.stat("device.dispatches") / n;
}

// A build, its deposits already pushed by the host's tasks: it takes their blocks (the
// pass's take), builds from them in place, and frees them but for the chunk the pass keeps
// for its next fill.
void build_lib(benchmark::State& state, Dist dist, uint32_t n, Policy policy, uint32_t threads) {
    Deposits const& in = last<Deposits>(dist, n);
    csk::DeviceDesc dd;
    dd.threads = threads;
    csk::Device const dev(dd);
    bool const timed = policy == kTimedKnn;
    csk::PhotonDeposits<RgbPhoton> const pass(dev, {.timed = timed, .capacity = n});
    csk::PhotonMap map(dev);
    csk::Radius const r = radius(policy);
    for (auto _ : state) {
        fill(pass, in, timed);
        auto const t0 = Clock::now();
        bool const ok = map.build(pass, r);
        state.SetIterationTime(seconds(t0));
        if (!ok) {
            state.SkipWithError("the build failed");
            break;
        }
    }
    state.SetItemsProcessed(state.iterations() * n);
    build_counters(state, dev);
}

// A map whose kernels hold about `density` photons: with Knn(density) radii a point lies
// in about as many photons' discs as each disc holds, and queries drawn as the deposits
// are, in random order.
struct LookupMap {
    csk::Device dev{csk::DeviceDesc{}};
    csk::PhotonMap map{dev};
    uint32_t density;
    csk::PhotonMapView<RgbPhoton> view;
    std::vector<csk::Query> q;
    double found = 0.0; // photons in a query's kernel, on average
    std::string error;

    LookupMap(Dist dist, uint32_t n, uint32_t k) : density(k), q(kQueries) {
        csk::PhotonDeposits<RgbPhoton> const pass(dev, {.capacity = n});
        fill(pass, Deposits(dist, n), false);
        if (!map.build(pass, csk::Radius::knn(k, kSceneRadius))) {
            error = "the build failed";
            return;
        }
        view = map.view<RgbPhoton>();
        Deposits const at(dist, kQueries, 2);
        std::mt19937 rng(3);
        std::uniform_real_distribution<float> u(0.f, 1.f);
        uint64_t total = 0;
        for (uint32_t j = 0; j < kQueries; ++j) {
            q[j].x = at.d[j].pos;
            q[j].u = u(rng);
            csk::gather(view, q[j], csk::Kernel::Cone, [&](uint32_t, float) { ++total; });
        }
        found = static_cast<double>(total) / kQueries;
    }
};

// Per query, one thread or many, each from its own place in the queries.
template <class F>
void lookup(benchmark::State& state, Dist dist, uint32_t n, uint32_t density, F const& f) {
    LookupMap const& m = last<LookupMap>(dist, n, density);
    if (!m.error.empty()) {
        state.SkipWithError(m.error);
        return;
    }
    auto j = static_cast<uint32_t>(state.thread_index()) * (kQueries / 64);
    for (auto _ : state) {
        auto r = f(m, m.q[j++ & (kQueries - 1)]);
        benchmark::DoNotOptimize(r);
    }
    state.SetItemsProcessed(state.iterations());
    state.counters["found"] = benchmark::Counter(m.found, benchmark::Counter::kAvgThreads);
}

// Lookups as closures, so each inlines into its loop.
auto const pick_lib = [](LookupMap const& m, csk::Query const& q) {
    csk::Picked const p =
        csk::pick(m.view, q, csk::Kernel::Cone, csk::FluxLuminance<RgbPhoton>{m.view, kLum});
    return p ? m.view[p.index].flux * p.scale : Vec3f{};
};

auto const gather_lib = [](LookupMap const& m, csk::Query const& q) {
    Vec3f sum;
    csk::gather(m.view, q, csk::Kernel::Cone,
                [&](uint32_t i, float w) { sum = sum + m.view[i].flux * w; });
    return sum;
};

// Jensen's estimate over the `density` nearest, within the receiver [Jen01c 2.3.1].
auto const gather_knn_lib = [](LookupMap const& m, csk::Query const& q) {
    csk::HeapEntry heap[kMaxDensity];
    Vec3f sum;
    float const r2 = csk::gather_knn(m.view, q, m.density, kSceneRadius, heap,
                                     [&](uint32_t i, float) { sum = sum + m.view[i].flux; });
    return sum / (csk::pi<float> * r2);
};

// The CPUs this process may run on, as taskset leaves them.
int cpus() {
#if defined(__linux__)
    cpu_set_t s;
    if (sched_getaffinity(0, sizeof(s), &s) == 0)
        return CPU_COUNT(&s);
#endif
    return static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
}

// A pool that schedules as pbrt-v4's ParallelFor does (src/pbrt/util/parallel.cpp:66-102
// and 291-305 at 20e41fd), written from that behaviour with none of its code: T - 1
// workers and the calling thread, which helps, take chunks of max(1, n / 8T) indices
// under one mutex, and one condition variable, notified (all) when a loop is enqueued and
// when one finishes, wakes them. One loop at a time, as a build dispatches them.
class PbrtPool {
  public:
    explicit PbrtPool(uint32_t threads) : threads_(threads) {
        for (uint32_t i = 1; i < threads; ++i)
            workers_.emplace_back([this] {
                std::unique_lock<std::mutex> lock(m_);
                while (!stop_)
                    step(lock);
            });
    }
    PbrtPool(PbrtPool const&) = delete;
    PbrtPool& operator=(PbrtPool const&) = delete;
    ~PbrtPool() {
        {
            std::scoped_lock const lock(m_);
            stop_ = true;
        }
        cv_.notify_all();
        for (std::thread& w : workers_)
            w.join();
    }

    // CSKDeviceDesc::dispatch.
    static void dispatch(void* user, uint32_t n, CSKTaskFunction task, void* task_user) {
        auto& p = *static_cast<PbrtPool*>(user);
        std::unique_lock<std::mutex> lock(p.m_);
        p.loop_ = {task, task_user, 0, n, std::max(1u, n / (8 * p.threads_)), 0};
        p.cv_.notify_all();
        while (p.loop_.next < p.loop_.end || p.loop_.active > 0)
            p.step(lock);
    }

  private:
    struct Loop {
        CSKTaskFunction task = nullptr;
        void* user = nullptr;
        uint32_t next = 0, end = 0, chunk = 1, active = 0;
    };

    // Runs the loop's next chunk if it has one, else waits to be notified.
    void step(std::unique_lock<std::mutex>& lock) {
        Loop& l = loop_;
        if (l.next >= l.end) {
            cv_.wait(lock);
            return;
        }
        uint32_t const lo = l.next, hi = lo + std::min(l.chunk, l.end - lo);
        CSKTaskFunction const task = l.task;
        void* const user = l.user;
        l.next = hi;
        ++l.active;
        lock.unlock();
        for (uint32_t i = lo; i < hi; ++i)
            task(user, i);
        lock.lock();
        if (--l.active == 0 && l.next >= l.end)
            cv_.notify_all();
    }

    uint32_t const threads_;
    std::mutex m_;
    std::condition_variable cv_;
    Loop loop_;
    bool stop_ = false;
    std::vector<std::thread> workers_;
};

// pbrt-v4's SPPM records: a visible point's SPPMPixel* (8 B), and an SPPMPhoton {Vector3f
// wi; SampledSpectrum beta;} (28 B, four wavelengths).
using VisiblePoint = uint64_t;
struct SppmPhoton {
    Vec3f wi;
    float beta[4];
};
static_assert(sizeof(SppmPhoton) == 28);

// A file's native-endian float32s; empty if it cannot be read.
std::vector<float> floats(std::string const& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f)
        return {};
    std::vector<float> v(static_cast<std::size_t>(f.tellg()) / sizeof(float));
    f.seekg(0);
    f.read(reinterpret_cast<char*>(v.data()),
           static_cast<std::streamsize>(v.size() * sizeof(float)));
    return f ? v : std::vector<float>{};
}

// One SPPM iteration's two sides: the visible points with their radii, and the photon
// deposits, each in its host's order.
struct SppmData {
    std::vector<Vec3f> vp, ph;
    std::vector<float> r;
    std::string error;

    // Unsourced shapes. n_vp visible points, one a pixel, jittered over the receiver (z = 0,
    // the unit square) in scanline order; r0 is 1.5 pixels at 128^2, near caustic-glass's
    // 0.08 over its floor's pixels. A band of a quarter of them, which no photon reached,
    // keeps r0; the rest have shrunk to 0.33 r0. n_ph deposits in trace order: half on the
    // receiver as kCaustic's, half on a caster above it, a sphere no visible point lies on.
    SppmData(uint32_t n_vp, uint32_t n_ph, uint32_t seed = 1) {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> u(0.f, 1.f);
        std::normal_distribution<float> g(0.f, 0.05f), n01(0.f, 1.f);
        float const r0 = 1.5f / 128.0f;
        auto const side = static_cast<uint32_t>(std::ceil(std::sqrt(static_cast<double>(n_vp))));
        for (uint32_t i = 0; i < n_vp; ++i) {
            vp.push_back({(static_cast<float>(i % side) + u(rng)) / static_cast<float>(side),
                          (static_cast<float>(i / side) + u(rng)) / static_cast<float>(side), 0.f});
            r.push_back(vp.back().y < 0.25f ? r0 : 0.33f * r0);
        }
        for (uint32_t i = 0; i < n_ph; ++i) {
            if (i % 2) {
                Vec3f const d{n01(rng), n01(rng), n01(rng)};
                ph.push_back(Vec3f{0.5f, 0.5f, 0.5f} + d * (0.25f / length(d)));
            } else {
                ph.push_back(i / 2 % 3 ? Vec3f{0.5f + g(rng), 0.5f + g(rng), 0.f}
                                       : Vec3f{u(rng), u(rng), 0.f});
            }
        }
    }

    // A dump (bench/README.md): <path>.vp, (x, y, z, r) a visible point, and <path>.ph,
    // (x, y, z) a deposit. A visible point whose radius is not finite and > 0 is dropped:
    // pbrt's never is, and a ball query of radius 0 or inf would walk the whole map.
    explicit SppmData(std::string const& path) {
        std::vector<float> const v = floats(path + ".vp"), p = floats(path + ".ph");
        if (v.empty() || p.empty() || v.size() % 4 || p.size() % 3) {
            error = "cannot read " + path + ".vp and .ph";
            return;
        }
        for (std::size_t i = 0; i < v.size(); i += 4)
            if (std::isfinite(v[i + 3]) && v[i + 3] > 0.0f) {
                vp.push_back({v[i], v[i + 1], v[i + 2]});
                r.push_back(v[i + 3]);
            }
        for (std::size_t i = 0; i < p.size(); i += 3)
            ph.push_back({p[i], p[i + 1], p[i + 2]});
    }
};

// The host's tasks' blocks: SPPM's visible points at their radii, or its deposits.
template <class R>
void push_block(csk::PhotonDeposits<R> const& pass, SppmData const& d, bool, uint32_t b,
                uint32_t size) {
    constexpr bool kVp = std::is_same_v<R, VisiblePoint>;
    auto const n = static_cast<uint32_t>(kVp ? d.vp.size() : d.ph.size());
    auto block = pass.block(b);
    for (uint32_t i = b * size; i < std::min(n, (b + 1) * size); ++i)
        if constexpr (kVp)
            block.push({d.vp[i], d.r[i]}, i);
        else
            block.push({d.ph[i]}, SppmPhoton{{0.f, 0.f, 1.f}, {1.f, 1.f, 1.f, 1.f}});
}

template <class R> void fill(csk::PhotonDeposits<R> const& pass, SppmData const& d) {
    auto const n = std::is_same_v<R, VisiblePoint> ? d.vp.size() : d.ph.size();
    for (uint32_t b = 0; b * kBlock < n; ++b)
        push_block(pass, d, false, b, kBlock);
}

// SPPM's builds: the visible points Deposited (classic) or the deposits PerQuery (photon
// storing), with pbrt's records, on the default backend or the pbrt-like pool.
// With `fresh`, each build has new synthetic data, as each SPPM iteration does: repeated
// input lets the branch predictor learn a build of up to about 2^10 deposits.
template <Policy P, class... K>
void build_sppm(benchmark::State& state, uint32_t threads, bool pool, bool fresh, K... key) {
    using R = std::conditional_t<P == kDeposited, VisiblePoint, SppmPhoton>;
    std::optional<SppmData> data;
    SppmData const* d = &last<SppmData>(key...);
    if (!d->error.empty()) {
        state.SkipWithError(d->error);
        return;
    }
    std::optional<PbrtPool> pbrt;
    csk::DeviceDesc dd;
    dd.threads = threads;
    if (pool) {
        pbrt.emplace(static_cast<uint32_t>(cpus()));
        dd.dispatch = PbrtPool::dispatch;
        dd.dispatch_user = &*pbrt;
    }
    csk::Device const dev(dd);
    csk::PhotonDeposits<R> const pass(dev);
    csk::PhotonMap map(dev);
    uint32_t seed = 1;
    for (auto _ : state) {
        if constexpr (std::is_constructible_v<SppmData, K..., uint32_t>)
            if (fresh)
                d = &data.emplace(key..., ++seed);
        fill(pass, *d);
        auto const t0 = Clock::now();
        bool const ok = map.build(pass, radius(P));
        state.SetIterationTime(seconds(t0));
        if (!ok) {
            state.SkipWithError("the build failed");
            break;
        }
    }
    state.SetItemsProcessed(state.iterations() *
                            static_cast<int64_t>(P == kDeposited ? d->vp.size() : d->ph.size()));
    build_counters(state, dev);
}

// A pass pushed by the host's tasks, a block each on every CPU through the pbrt-like pool,
// then built on the default backend, timed together: the pass's appends, its take and the
// build. build/lib and build/sppm time the build alone, after one thread's fill(). push_ms
// is the push's part.
template <class R, class D>
void push(benchmark::State& state, D const& d, uint32_t n, uint32_t size, bool timed,
          Policy policy) {
    PbrtPool pool(static_cast<uint32_t>(cpus()));
    csk::Device const dev(csk::DeviceDesc{});
    csk::PhotonDeposits<R> const pass(dev, {.timed = timed});
    csk::PhotonMap map(dev);
    csk::Radius const r = radius(policy);
    auto task = [&](uint32_t b) { push_block(pass, d, timed, b, size); };
    double pushed = 0.0;
    for (auto _ : state) {
        auto const t0 = Clock::now();
        PbrtPool::dispatch(
            &pool, (n + size - 1) / size,
            [](void* u, uint32_t b) { (*static_cast<decltype(task)*>(u))(b); }, &task);
        pushed += seconds(t0);
        bool const ok = map.build(pass, r);
        state.SetIterationTime(seconds(t0));
        if (!ok) {
            state.SkipWithError("the build failed");
            break;
        }
    }
    state.SetItemsProcessed(state.iterations() * n);
    build_counters(state, dev);
    state.counters["push_ms"] =
        1e3 * pushed /
        static_cast<double>(std::max<benchmark::IterationCount>(state.iterations(), 1));
}

// Per query, the pairs found and, as csk::gather walks (detail::walk<kGatherScan> with
// counting lambdas), the ranges popped (calls to reach2) and the nodes visited.
struct WalkCounts {
    double found = 0.0, pops = 0.0, visits = 0.0;
    uint64_t pairs = 0;
};
template <class R>
WalkCounts walk_counts(csk::PhotonMapView<R> const& m, std::vector<csk::Query> const& qs) {
    WalkCounts c;
    uint64_t pops = 0, visits = 0;
    for (csk::Query const& q : qs) {
        csk::detail::walk<csk::detail::kGatherScan>(
            m.nodes, m.n, q.x,
            [&](uint32_t i) {
                ++pops;
                float const r = csk::kernel_radius(m.nodes[i].csk_reach, q.r);
                return r * r;
            },
            [&](uint32_t, float) { ++visits; }, csk::detail::box_offset(q.x, m.lo, m.hi));
        csk::gather(m, q, csk::Kernel::Uniform, [&](uint32_t, float) { ++c.pairs; });
    }
    double const n = static_cast<double>(std::max<std::size_t>(qs.size(), 1));
    c.found = static_cast<double>(c.pairs) / n;
    c.pops = static_cast<double>(pops) / n;
    c.visits = static_cast<double>(visits) / n;
    return c;
}

// Both styles' maps over one iteration's data, and each style's queries: the photons'
// point queries over the visible points, and the visible points' ball queries over the
// photons. Both must find the same pairs (PhotonMap.StylesFindTheSamePairs).
struct SppmMaps {
    csk::Device dev{csk::DeviceDesc{}};
    csk::PhotonMap vp_map{dev}, photon_map{dev};
    csk::PhotonMapView<VisiblePoint> vps;
    csk::PhotonMapView<SppmPhoton> photons;
    std::vector<csk::Query> point, ball;
    WalkCounts point_counts, ball_counts;
    std::string error;

    template <class... K> explicit SppmMaps(K... key) {
        SppmData const d(key...);
        error = d.error;
        csk::PhotonDeposits<VisiblePoint> const vp_pass(dev);
        csk::PhotonDeposits<SppmPhoton> const photon_pass(dev);
        fill(vp_pass, d);
        fill(photon_pass, d);
        if (error.empty() && (!vp_map.build(vp_pass, radius(kDeposited)) ||
                              !photon_map.build(photon_pass, radius(kPerQuery))))
            error = "the build failed";
        if (!error.empty())
            return;
        vps = vp_map.view<VisiblePoint>();
        photons = photon_map.view<SppmPhoton>();
        for (Vec3f const& x : d.ph)
            point.push_back({x});
        for (std::size_t i = 0; i < d.vp.size(); ++i)
            ball.push_back({d.vp[i], 0.0f, d.r[i]});
        point_counts = walk_counts(vps, point);
        ball_counts = walk_counts(photons, ball);
        if (point_counts.pairs != ball_counts.pairs)
            error = "the styles find different pairs";
    }
};

// One SPPM lookup an iteration, all of a style's queries in their order before any
// repeats, Uniform as pbrt's: a photon's point query (classic, the visitor reading its
// pixel) or a visible point's ball query (photon storing, reading its photon).
template <bool Point, class... K> void sppm_lookup(benchmark::State& state, K... key) {
    SppmMaps const& m = last<SppmMaps>(key...);
    std::vector<csk::Query> const& qs = Point ? m.point : m.ball;
    if (!m.error.empty() || qs.empty()) {
        state.SkipWithError(m.error.empty() ? "no queries" : m.error);
        return;
    }
    std::size_t j = 0;
    for (auto _ : state) {
        float sum = 0.0f;
        uint64_t pixels = 0;
        if constexpr (Point)
            csk::gather(m.vps, qs[j], csk::Kernel::Uniform, [&](uint32_t i, float w) {
                pixels += m.vps[i];
                sum += w;
            });
        else
            csk::gather(m.photons, qs[j], csk::Kernel::Uniform,
                        [&](uint32_t i, float w) { sum += w * m.photons[i].beta[0]; });
        benchmark::DoNotOptimize(sum);
        benchmark::DoNotOptimize(pixels);
        if (++j == qs.size())
            j = 0;
    }
    state.SetItemsProcessed(state.iterations());
    WalkCounts const& c = Point ? m.point_counts : m.ball_counts;
    state.counters["found"] = c.found;
    state.counters["pops"] = c.pops;
    state.counters["visits"] = c.visits;
    state.counters["pairs"] = static_cast<double>(c.pairs);
}

// An SPPM build on one thread, on all through the default backend, and on all through
// the pbrt-like pool.
template <Policy P, class... K> void register_build_sppm(std::string const& name, K... key) {
    for (int b = 0; b < 3; ++b)
        benchmark::RegisterBenchmark(name + (b ? "/threads:all" : "/threads:1") +
                                         (b == 2 ? "/pbrt_pool" : ""),
                                     build_sppm<P, K...>, b ? 0u : 1u, b == 2, false, key...)
            ->UseManualTime()
            ->Unit(benchmark::kMillisecond);
}

[[maybe_unused]] bool const registered = [] {
    for (Dist dist : {kCaustic, kUniform})
        for (uint32_t n : {10000u, 100000u, 1000000u}) {
            std::string const at = std::string("/") + kDistName[dist] + "/n:" + std::to_string(n);
            for (Policy p : {kKnn, kGlobal, kDeposited, kTimedKnn}) {
                for (uint32_t t : {1u, 0u})
                    benchmark::RegisterBenchmark(std::string("build/lib/") + kPolicyName[p] + at +
                                                     (t ? "/threads:1" : "/threads:all"),
                                                 build_lib, dist, n, p, t)
                        ->UseManualTime()
                        ->Unit(benchmark::kMillisecond);
                if (p == kKnn && dist == kCaustic && n >= 100000)
                    benchmark::RegisterBenchmark("push/lib/knn" + at + "/threads:all",
                                                 [=](benchmark::State& s) {
                                                     push<RgbPhoton>(s, last<Deposits>(dist, n), n,
                                                                     kBlock, false, kKnn);
                                                 })
                        ->UseManualTime()
                        ->Unit(benchmark::kMillisecond);
            }
        }

    int const threads = cpus();
    for (Dist dist : {kCaustic, kUniform})
        for (uint32_t n : {100000u, 1000000u})
            for (uint32_t density : {8u, 32u, kMaxDensity}) {
                std::string const at = std::string("/") + kDistName[dist] +
                                       "/n:" + std::to_string(n) +
                                       "/density:" + std::to_string(density);
                auto const add = [&](std::string const& name, auto f) {
                    benchmark::RegisterBenchmark(name + at, [=](benchmark::State& s) {
                        lookup(s, dist, n, density, f);
                    })->UseRealTime();
                };
                add("lookup/pick/lib", pick_lib);
                add("lookup/gather/lib", gather_lib);
                add("lookup/gather_knn/lib", gather_knn_lib);
            }

    // SPPM at 128^2 and 512^2 pixels, with the deposits of as many photons (pbrt's
    // default photonsperiteration).
    for (auto const& [n_vp, n_ph] : {std::pair{16384u, 40960u}, std::pair{262144u, 262144u}}) {
        std::string const at = "/vps:" + std::to_string(n_vp) + "/photons:" + std::to_string(n_ph);
        benchmark::RegisterBenchmark("lookup/point/deposited" + at,
                                     sppm_lookup<true, uint32_t, uint32_t>, n_vp, n_ph)
            ->UseRealTime();
        benchmark::RegisterBenchmark("lookup/ball/per_query" + at,
                                     sppm_lookup<false, uint32_t, uint32_t>, n_vp, n_ph)
            ->UseRealTime();
    }
    for (uint32_t n : {16384u, 32768u, 262144u}) {
        register_build_sppm<kDeposited>("build/sppm/deposited/n:" + std::to_string(n), n, 0u);
        register_build_sppm<kPerQuery>("build/sppm/per_query/n:" + std::to_string(n), 0u, n);
        // A block a ParallelFor range of pbrt-v4's, max(1, n / 8T) deposits (the pool's).
        uint32_t const size = std::max(1u, n / (8 * static_cast<uint32_t>(threads)));
        for (bool deposited : {true, false})
            benchmark::RegisterBenchmark(
                std::string("push/sppm/") + (deposited ? "deposited" : "per_query") +
                    "/n:" + std::to_string(n) + "/threads:all",
                [=](benchmark::State& s) {
                    if (deposited)
                        push<VisiblePoint>(s, last<SppmData>(n, 0u), n, size, false, kDeposited);
                    else
                        push<SppmPhoton>(s, last<SppmData>(0u, n), n, size, false, kPerQuery);
                })
                ->UseManualTime()
                ->Unit(benchmark::kMillisecond);
    }
    // One thread, fresh data each build: a build below the tree's task grain is one serial
    // fused tail, and one above it runs its tasks one after another, so bottom_ms over
    // their number is a task's time, which sets the grain's floor (photon_map.cpp kTreeTask).
    for (uint32_t n = 512; n < 16384; n *= 2)
        for (bool deposited : {true, false})
            benchmark::RegisterBenchmark(std::string("build/sppm/") +
                                             (deposited ? "deposited" : "per_query") +
                                             "/n:" + std::to_string(n) + "/threads:1",
                                         deposited ? build_sppm<kDeposited, uint32_t, uint32_t>
                                                   : build_sppm<kPerQuery, uint32_t, uint32_t>,
                                         1u, false, true, deposited ? n : 0u, deposited ? 0u : n)
                ->UseManualTime()
                ->Unit(benchmark::kMillisecond);

    // Real iterations: every <name>.vp in CSK_BENCH_SPPM_DIR, beside its <name>.ph.
    if (char const* dir = std::getenv("CSK_BENCH_SPPM_DIR")) {
        std::vector<std::filesystem::path> dumps;
        std::error_code ec;
        for (std::filesystem::directory_iterator it(dir, ec), end; !ec && it != end;
             it.increment(ec))
            if (it->path().extension() == ".vp")
                dumps.push_back(it->path().parent_path() / it->path().stem());
        if (ec)
            benchmark::RegisterBenchmark("sppm/unreadable",
                                         [m = std::string(dir) + ": " + ec.message()](
                                             benchmark::State& s) { s.SkipWithError(m); });
        std::sort(dumps.begin(), dumps.end());
        for (std::filesystem::path const& d : dumps) {
            std::string const path = d.string(), at = "sppm/" + d.filename().string();
            benchmark::RegisterBenchmark(at + "/point/deposited", sppm_lookup<true, std::string>,
                                         path)
                ->UseRealTime();
            benchmark::RegisterBenchmark(at + "/ball/per_query", sppm_lookup<false, std::string>,
                                         path)
                ->UseRealTime();
            register_build_sppm<kDeposited>(at + "/build/deposited", path);
            register_build_sppm<kPerQuery>(at + "/build/per_query", path);
        }
    }
    return true;
}();

} // namespace
