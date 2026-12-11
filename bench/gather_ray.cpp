// Volume points (plan-m4 4.5): gather_ray, the library's walk over implicit boxes and scalar
// reach (arm A), beside Jar08 Alg. 1's per-node boxes (arm B, here only), on the fog's map and
// a synthetic light shaft.
#include <causticskit/causticskit.hpp>

#include <algorithm>
#include <benchmark/benchmark.h>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <random>
#include <ranges>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

CSK_NAMESPACE_USE

namespace {

using csk::RayQuery;
using csk::RgbPhoton;
using csk::Vec3f;
using csk::detail::Bounds3f;
using View = csk::PhotonMapView<RgbPhoton>;

constexpr uint32_t kRes = 128; // a camera's pixels a side, the fog's
constexpr csk::Kernel kKernel = csk::Kernel::Biweight;
csk::HgMedium const kMedium{{0.9f, 0.5f, 1.4f}, {1.3f, 0.8f, 1.7f}, 0.3f}; // cskref's fog's
RgbPhoton const kRecord{{0.f, 0.f, 1.f}, Vec3f(1.f), csk::kNone, 1.f};

enum Arm { kLib, kBoxes };
char const* const kArmName[] = {"lib", "boxes"};
// An orthographic camera's rays and a pinhole's cones, clipping each photon's radius to a pixel's,
// and the orthographic rays again at the photons' own, as Jar08's estimate and cskref's
// progressive fog query.
enum Rays { kStraight, kCone, kUnclipped };
char const* const kRaysName[] = {"straight", "cone", "unclipped"};

// Arm B [Jar08 4, Alg. 1]: range [lo, hi)'s box, at its middle in a sparse array, holds its
// photons' balls, each rounded outward as walk_ray steps its bounds.
Bounds3f build_boxes(View const& m, Bounds3f* box, uint32_t lo, uint32_t hi) {
    uint32_t const mid = lo + (hi - lo) / 2;
    Bounds3f b;
    auto const ball = [&](uint32_t i) {
        for (int a = 0; a < 3; ++a) {
            float const l = m.nodes[i].pos[a] - m.nodes[i].radius,
                        h = m.nodes[i].pos[a] + m.nodes[i].radius;
            b.lo[a] = (std::min)(b.lo[a], l - std::abs(l) * 0x1p-23f);
            b.hi[a] = (std::max)(b.hi[a], h + std::abs(h) * 0x1p-23f);
        }
    };
    if (hi - lo <= csk::detail::kLeaf) {
        for (uint32_t i = lo; i < hi; ++i)
            ball(i);
    } else {
        ball(mid);
        for (Bounds3f const& c : {build_boxes(m, box, lo, mid), build_boxes(m, box, mid + 1, hi)})
            b = expand(expand(b, c.lo), c.hi);
    }
    return box[mid] = b;
}

// walk_ray's walk, testing each range's own box where walk_ray tests its region box grown by
// its reach, so the query's radius never narrows it. The boxes grow as walk_ray's do, at the
// root's widest radius and farthest projection.
template <class Pop, class Visit>
void walk_boxes(View const& m, Bounds3f const* box, RayQuery const& q, Pop&& pop, Visit&& visit) {
    if (!m.n)
        return;
    Vec3f const inv{1.0f / q.d.x, 1.0f / q.d.y, 1.0f / q.d.z};
    Bounds3f const& root = box[m.n / 2];
    Vec3f const c{inv.x < 0.0f ? root.lo.x : root.hi.x, inv.y < 0.0f ? root.lo.y : root.hi.y,
                  inv.z < 0.0f ? root.lo.z : root.hi.z};
    float t = dot(c - q.o, q.d);
    t = t < q.t1 ? t : q.t1;
    if (!(t >= q.t0))
        return;
    float const e = (m.nodes[m.n / 2].csk_reach + t) * 0x1p-21f;
    struct Range {
        uint32_t lo, hi;
    };
    Range todo[32];
    int top = 0;
    todo[top++] = {0u, m.n};
    while (top > 0) {
        for (Range r = todo[--top];;) {
            uint32_t const mid = r.lo + (r.hi - r.lo) / 2;
            pop(mid);
            Vec3f glo, ghi;
            for (int a = 0; a < 3; ++a) {
                float const l = box[mid].lo[a] - e, h = box[mid].hi[a] + e;
                glo[a] = l - std::abs(l) * 0x1p-23f;
                ghi[a] = h + std::abs(h) * 0x1p-23f;
            }
            if (!csk::detail::slab(q.o, inv, glo, ghi, q.t0, q.t1))
                break;
            if (r.hi - r.lo <= csk::detail::kLeaf) {
                for (uint32_t i = r.lo; i < r.hi; ++i)
                    visit(i);
                break;
            }
            visit(mid);
            todo[top++] = {mid + 1, r.hi};
            r.hi = mid;
        }
    }
}

// gather_ray over arm B's walk: its photon test, verbatim but for times and accept, which
// these maps don't use.
template <class Visit>
void gather_boxes(View const& m, Bounds3f const* box, RayQuery const& q, Visit&& visit) {
    walk_boxes(
        m, box, q, [](uint32_t) {},
        [&](uint32_t i) {
            Vec3f const v = m.nodes[i].pos - q.o;
            float const t = dot(v, q.d);
            if (!(t >= q.t0 && t < q.t1))
                return;
            float const d2 = length_squared(v - q.d * t);
            float const r = csk::kernel_radius(m.nodes[i].radius, q.r(t));
            if (!(d2 < r * r))
                return;
            float const w = csk::kernel(kKernel, 1.0f, d2, r);
            if (w > 0.0f)
                visit(i, t, w);
        });
}

// kRes^2 rays up +z from the base of the box [lo, hi] to its far side, of half a pixel's
// radius at the base: an orthographic camera's over the base, or a pinhole's as far below it as
// it is wide, a cone widening by half a pixel's angle [Sik25 4.1].
std::vector<RayQuery> camera(Vec3f lo, Vec3f hi, Rays rays) {
    float const w = (std::max)(hi.x - lo.x, hi.y - lo.y);
    Vec3f const pinhole{(lo.x + hi.x) / 2.0f, (lo.y + hi.y) / 2.0f, lo.z - w};
    auto const at = [](uint32_t k) { return (static_cast<float>(k) + 0.5f) / kRes - 0.5f; };
    std::vector<RayQuery> v(kRes * kRes);
    for (uint32_t p = 0; p < kRes * kRes; ++p) {
        RayQuery& q = v[p];
        q.o = {pinhole.x + w * at(p % kRes), pinhole.y + w * at(p / kRes), lo.z};
        q.d = rays == kCone ? (q.o - pinhole) / length(q.o - pinhole) : Vec3f{0.f, 0.f, 1.f};
        q.t1 = csk::detail::kInfinity;
        for (int a = 0; a < 3; ++a)
            q.t1 = (std::min)(q.t1, ((q.d[a] < 0.0f ? lo[a] : hi[a]) - q.o[a]) / q.d[a]);
        q.dr = rays == kCone ? 0.5f / kRes : 0.0f;
        q.r0 = rays == kCone ? q.dr * length(q.o - pinhole) : 0.5f * w / kRes;
    }
    return v;
}

// Per ray, the photons found, the ranges popped (box tests; arm A's calls to reach) and the
// nodes distance-tested.
struct Counts {
    double found = 0.0, pops = 0.0, visits = 0.0;
};

// A map's photons, its radius policy and its straight rays, the camera's if none.
struct Input {
    std::vector<csk::Deposit> d;
    csk::Radius radius = csk::Radius::deposited();
    std::vector<RayQuery> straight;
    std::string error;
};

// cskref fog --dump's file (fog.cpp dump): n and m, uint32, then n photons' x, y, z and radius,
// Knn(32)'s, and m rays' o, d, t0, t1 and r0, floats.
Input fog_input(char const* path) {
    Input in;
    std::ifstream f(path, std::ios::binary);
    uint32_t n[2] = {};
    f.read(reinterpret_cast<char*>(n), sizeof(n));
    std::vector<float> v(4 * std::size_t{n[0]} + 9 * std::size_t{n[1]});
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(v.size() * 4));
    if (!f || f.peek() != std::char_traits<char>::eof() || !n[1]) {
        in.error = std::string(path) + ": not a fog dump";
        return in;
    }
    float const* x = v.data();
    for (uint32_t i = 0; i < n[0]; ++i, x += 4)
        in.d.push_back({{x[0], x[1], x[2]}, x[3]});
    for (uint32_t j = 0; j < n[1]; ++j, x += 9)
        in.straight.push_back({{x[0], x[1], x[2]}, {x[3], x[4], x[5]}, x[6], x[7], x[8]});
    return in;
}

// 2^20 photons in the unit cube, under Knn(32) as the fog's: uniform, and a shaft along x
// through its centre, Gaussian across (sigma 0.05), its axis 10 times as dense, so 20 pi
// sigma^2 of it for each uniform photon. The shape is unsourced.
Input shaft_input() {
    Input in;
    in.radius = csk::Radius::knn(32);
    std::mt19937 rng(1);
    std::uniform_real_distribution<float> u(0.f, 1.f);
    std::normal_distribution<float> g(0.5f, 0.05f);
    float const k = 20.0f * csk::pi<float> * 0.05f * 0.05f;
    for (uint32_t i = 0; i < (1u << 20); ++i)
        in.d.push_back({u(rng) < k / (1.0f + k) ? Vec3f{u(rng), g(rng), g(rng)}
                                                : Vec3f{u(rng), u(rng), u(rng)}});
    return in;
}

using Hits = std::vector<std::tuple<uint32_t, uint32_t, uint32_t>>; // (i, t, w) as bits

// A map, arm B's boxes and the rays, along which both arms find the same photons.
struct Data {
    csk::Device dev{csk::DeviceDesc{}};
    csk::PhotonMap map{dev};
    View view;
    std::vector<Bounds3f> boxes;
    std::vector<RayQuery> rays[3];
    Counts counts[2][3]; // an arm's, by rays
    std::string error;

    explicit Data(Input const& in) : error(in.error) {
        if (!error.empty())
            return;
        csk::PhotonDeposits<RgbPhoton> const pass(dev,
                                                  {.capacity = static_cast<int64_t>(in.d.size())});
        for (auto block = pass.block(0); csk::Deposit const& d : in.d)
            block.push(d, kRecord);
        if (!map.build(pass, in.radius)) {
            error = "the build failed";
            return;
        }
        view = map.view<RgbPhoton>();
        boxes.resize(view.n);
        if (view.n)
            build_boxes(view, boxes.data(), 0, view.n);
        rays[kStraight] = in.straight.empty() ? camera(view.lo, view.hi, kStraight) : in.straight;
        rays[kCone] = camera(view.lo, view.hi, kCone);
        rays[kUnclipped] = rays[kStraight];
        for (RayQuery& q : rays[kUnclipped])
            q.r0 = 0.0f;
        for (int s = 0; s < 3; ++s) {
            Counts* c[2] = {&counts[kLib][s], &counts[kBoxes][s]};
            for (std::size_t p = 0; p < rays[s].size(); ++p) {
                RayQuery const& q = rays[s][p];
                Hits hits[2];
                auto const into = [&](Arm a) {
                    return [&, a](uint32_t i, float t, float w) {
                        hits[a].emplace_back(i, std::bit_cast<uint32_t>(t),
                                             std::bit_cast<uint32_t>(w));
                    };
                };
                csk::gather_ray(view, q, kKernel, into(kLib));
                gather_boxes(view, boxes.data(), q, into(kBoxes));
                // gather_ray's walk; its reach must stay gather_ray's (photon.h).
                csk::detail::walk_ray(
                    view.nodes, view.n, view.lo, view.hi, q,
                    [&](uint32_t i, float t) {
                        ++c[kLib]->pops;
                        return csk::kernel_radius(view.nodes[i].csk_reach, q.r(t));
                    },
                    [&](uint32_t) { ++c[kLib]->visits; });
                walk_boxes(
                    view, boxes.data(), q, [&](uint32_t) { ++c[kBoxes]->pops; },
                    [&](uint32_t) { ++c[kBoxes]->visits; });
                for (int a = 0; a < 2; ++a) {
                    std::sort(hits[a].begin(), hits[a].end());
                    c[a]->found += static_cast<double>(hits[a].size());
                }
                if (hits[kLib] != hits[kBoxes] && error.empty())
                    error = "the arms find different photons on " + std::string(kRaysName[s]) +
                            " ray " + std::to_string(p);
            }
            auto const m = static_cast<double>(rays[s].size());
            for (Counts* x : c)
                *x = {x->found / m, x->pops / m, x->visits / m};
        }
    }
};

Data const& fog() {
    static Data const d(fog_input(std::getenv("CSK_BENCH_FOG")));
    return d;
}
Data const& shaft() {
    static Data const d(shaft_input());
    return d;
}

// Every ray's gather_ray an iteration, through the fog's functor as cskref's host does; `ray` is
// the time a ray.
template <Arm A> void lookup(benchmark::State& state, Data const& (*data)(), Rays s) {
    Data const& d = data();
    if (!d.error.empty()) {
        state.SkipWithError(d.error);
        return;
    }
    for (auto _ : state)
        for (RayQuery const& q : d.rays[s]) {
            Vec3f sum;
            auto const visit = [&](uint32_t i, float t, float w) {
                sum = sum + kMedium(d.view[i], t, q) * w;
            };
            if constexpr (A == kLib)
                csk::gather_ray(d.view, q, kKernel, visit);
            else
                gather_boxes(d.view, d.boxes.data(), q, visit);
            benchmark::DoNotOptimize(sum);
        }
    state.counters["ray"] = benchmark::Counter(static_cast<double>(d.rays[s].size()),
                                               benchmark::Counter::kIsIterationInvariantRate |
                                                   benchmark::Counter::kInvert);
    Counts const& c = d.counts[A][s];
    state.counters["found"] = c.found;
    state.counters["pops"] = c.pops;
    state.counters["visits"] = c.visits;
}

// Arm B's boxes, built on one thread; `bytes` counts the ranges' boxes, not the sparse array.
void build(benchmark::State& state, Data const& (*data)()) {
    Data const& d = data();
    if (!d.error.empty()) {
        state.SkipWithError(d.error);
        return;
    }
    std::vector<Bounds3f> box(d.view.n);
    for (auto _ : state) {
        if (d.view.n)
            build_boxes(d.view, box.data(), 0, d.view.n);
        benchmark::DoNotOptimize(box.data());
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(state.iterations() * d.view.n);
    auto const ranges =
        std::ranges::count_if(box, [](Bounds3f const& b) { return b.lo.x <= b.hi.x; });
    state.counters["bytes"] = static_cast<double>(ranges) * sizeof(Bounds3f);
}

[[maybe_unused]] bool const registered = [] {
    std::vector<std::pair<char const*, Data const& (*)()>> data;
    if (std::getenv("CSK_BENCH_FOG"))
        data.emplace_back("fog", fog);
    data.emplace_back("shaft", shaft);
    for (auto const& [name, f] : data) {
        std::string const at = std::string("/") + name;
        benchmark::RegisterBenchmark("gather_ray/build/boxes" + at, build, f)
            ->Unit(benchmark::kMillisecond);
        for (Arm a : {kLib, kBoxes})
            for (Rays s : {kStraight, kCone, kUnclipped})
                benchmark::RegisterBenchmark("gather_ray/" + std::string(kArmName[a]) + at + "/" +
                                                 kRaysName[s],
                                             a == kLib ? lookup<kLib> : lookup<kBoxes>, f, s)
                    ->Unit(benchmark::kMillisecond);
    }
    return true;
}();

} // namespace
