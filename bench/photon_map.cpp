// CPU photon map benchmarks: storing, builds and lookups, with nanoflann's kd-tree as baseline.
#include <causticskit/causticskit.hpp>

#include <algorithm>
#include <array>
#include <benchmark/benchmark.h>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <tbb/task_arena.h>
#include <vector>

#include "baselines.h"
#include "frame.h"
#include "photons.h"

CSK_NAMESPACE_USE

namespace {

using namespace bench;
using csk::Kernel;
using csk::Query;
using csk::RgbPhoton;
using csk::Vec3f;

constexpr uint32_t kMost = 64; // the most photons a k-nearest lookup finds

csk::Luminance const kLum{{0.2722f, 0.6741f, 0.0537f}};                    // ACEScg
csk::HgMedium const kMedium{{0.9f, 0.5f, 1.4f}, {1.3f, 0.8f, 1.7f}, 0.3f}; // as tests/cskref's fog

// The radii: one global radius at which a pixel finds k photons on average, or Knn(k).
enum Radii { kOne, kOwn };
char const* const kRadiiName[] = {"global", "knn"};

// The library's map, with or without timed photons (motion blur [CJ02]).
class Lib {
  public:
    Lib(Dist dist, uint32_t n, bool timed = false)
        : dist_(dist), in_(last<Deposits>(dist, n)), timed_(timed),
          pass_(dev_, {.timed = timed, .capacity = n}) {}

    // Stores the pass, then returns the seconds of the build.
    double build(Radii radii, uint32_t k) {
        auto const n = static_cast<uint32_t>(in_->d.size());
        k_ = k;
        fill(pass_, *in_, timed_);
        bool ok = false;
        double const t = seconds([&] {
            ok = map_.build(pass_, radii == kOne ? csk::Radius::global(fixed_radius(dist_, n, k),
                                                                       2.0f / 3.0f, 0)
                                                 : csk::Radius::knn(k, kSceneRadius));
        });
        check(ok, "the build failed");
        view = map_.view<RgbPhoton>();
        return t;
    }
    double bytes() const { return dev_.stat("memory.bytes"); } // the map's memory

    // The estimate from every photon whose disc or ball contains the query point [Jen01c 2.3.1].
    Vec3f gather(Query const& q) const {
        Vec3f sum;
        csk::gather(view, q, Kernel::Uniform,
                    [&](uint32_t i, float w) { sum = sum + view[i].flux * w; });
        return sum;
    }
    // Jensen's estimate from the k nearest photons.
    Vec3f nearest(Query const& q) const {
        csk::HeapEntry heap[kMost];
        Vec3f sum;
        float const r2 = csk::gather_knn(view, q, k_, kSceneRadius, heap,
                                         [&](uint32_t i, float) { sum = sum + view[i].flux; });
        return sum / (csk::pi<float> * r2);
    }
    // One photon, picked in proportion to what it adds to the estimate.
    Vec3f pick(Query const& q) const {
        csk::Picked const p =
            csk::pick(view, q, Kernel::Uniform, csk::FluxLuminance<RgbPhoton>{view, kLum});
        return p ? view[p.index].flux * p.scale : Vec3f{};
    }
    // The fog's in-scattering along a camera ray [Jar08].
    Vec3f ray(csk::RayQuery const& q) const {
        Vec3f sum;
        csk::gather_ray(view, q, Kernel::Uniform, [&](uint32_t i, float t, float w) {
            sum = sum + kMedium(view[i], t, q) * w;
        });
        return sum;
    }

    csk::PhotonMapView<RgbPhoton> view;

  private:
    Dist dist_;
    std::shared_ptr<Deposits const> in_;
    bool timed_;
    uint32_t k_ = 0;
    csk::Device dev_{csk::DeviceDesc{}};
    csk::PhotonDeposits<RgbPhoton> pass_;
    csk::PhotonMap map_{dev_};
};

// The nanoflann baseline: its tree with default settings, then, as the library's build does,
// positions and records put into tree order and, for Knn, every photon's radius.
class Flann {
  public:
    Flann(Dist dist, uint32_t n)
        : dist_(dist), in_(last<Deposits>(dist, n)), deposits_(positions(*in_)), p_(n), rec_(n),
          radii_(n) {}

    double build(Radii radii, uint32_t k) {
        auto const n = static_cast<uint32_t>(p_.size());
        k_ = k;
        r_ = fixed_radius(dist_, n, k);
        return seconds([&] {
            points_.p = deposits_;
            tree_.buildIndex();
            tbb::parallel_for(0u, n, [&](uint32_t i) {
                p_[i] = deposits_[tree_.vAcc_[i]];
                rec_[i] = in_->rec[tree_.vAcc_[i]];
                tree_.vAcc_[i] = i;
            });
            points_.p = p_;
            if (radii == kOwn)
                tbb::parallel_for(0u, n, [&](uint32_t i) {
                    uint32_t j[kMost + 1];
                    float d2[kMost + 1];
                    radii_[i] =
                        std::sqrt(find(p_[i].data(), k + 1, j, d2) == k + 1 ? d2[k] : kCap2);
                });
        });
    }

    // Calls visit(i) for each photon within the global radius.
    template <class Visit> void within(Query const& q, Visit const& visit) const {
        baseline::Within in{r_ * r_, [&](uint32_t i, float) { visit(i); }};
        tree_.findNeighbors(in, &q.x.x);
    }
    // With one radius the kernel weight is computed once per query, not per photon.
    Vec3f gather(Query const& q) const {
        Vec3f sum;
        within(q, [&](uint32_t i) { sum = sum + rec_[i].flux; });
        return sum * csk::kernel(Kernel::Uniform, 1.0f, 0.0f, r_);
    }
    std::size_t nearest(Query const& q, uint32_t* i, float* d2) const {
        return find(&q.x.x, k_, i, d2);
    }
    Vec3f nearest(Query const& q) const {
        uint32_t i[kMost];
        float d2[kMost];
        std::size_t const n = nearest(q, i, d2);
        Vec3f sum;
        for (std::size_t j = 0; j < n; ++j)
            sum = sum + rec_[i[j]].flux;
        return sum / (csk::pi<float> * (n == k_ ? d2[n - 1] : kCap2));
    }
    RgbPhoton const& operator[](uint32_t i) const { return rec_[i]; }
    float radius(uint32_t i) const { return radii_[i]; }

  private:
    using Positions = std::vector<std::array<float, 3>>;
    static constexpr float kCap2 = kSceneRadius * kSceneRadius;

    static Positions positions(Deposits const& in) {
        Positions v;
        for (csk::Deposit const& d : in.d)
            v.push_back({d.pos.x, d.pos.y, d.pos.z});
        return v;
    }
    static nanoflann::KDTreeSingleIndexAdaptorParams params() {
        nanoflann::KDTreeSingleIndexAdaptorParams p;
        p.flags = nanoflann::KDTreeSingleIndexAdaptorFlags::SkipInitialBuildIndex;
        p.n_thread_build = static_cast<unsigned>(tbb::this_task_arena::max_concurrency());
        return p;
    }
    std::size_t find(float const* x, uint32_t k, uint32_t* i, float* d2) const {
        return tree_.rknnSearch(x, k, i, d2, kCap2);
    }

    Dist dist_;
    std::shared_ptr<Deposits const> in_;
    uint32_t k_ = 0;
    float r_ = 0.0f;
    Positions const deposits_;
    Positions p_;
    std::vector<RgbPhoton> rec_;
    std::vector<float> radii_;
    baseline::Points points_{deposits_};
    baseline::KdTree tree_{3, points_, params()};
};

// Both sides over the same deposits. Throws unless nanoflann's radii equal the library's bit for
// bit and, at sampled pixels, both find the same photons and the same k nearest distances.
struct Sides {
    Lib lib, timed;
    Flann flann;

    Sides(Dist dist, uint32_t n, Radii radii, uint32_t k)
        : lib(dist, n), timed(dist, n, true), flann(dist, n) {
        lib.build(radii, k);
        if (radii == kOwn) // Knn is the only policy that takes moving photons
            timed.build(radii, k);
        flann.build(radii, k);
        std::vector<float> own(n);
        for (uint32_t i = 0; radii == kOwn && i < n; ++i)
            own[flann[i].guide] = flann.radius(i);
        for (uint32_t i = 0; radii == kOwn && i < n; ++i)
            check(own[lib.view[i].guide] == lib.view.balls[i].radius,
                  "nanoflann's radii differ from the library's");
        std::vector<Query> const& qs = pixels(dist);
        std::size_t found = 0;
        for (std::size_t j = 0; j < qs.size(); j += 997) {
            std::vector<uint32_t> a, b;
            if (radii == kOne) {
                csk::gather(lib.view, qs[j], Kernel::Uniform,
                            [&](uint32_t i, float) { a.push_back(lib.view[i].guide); });
                flann.within(qs[j], [&](uint32_t i) { b.push_back(flann[i].guide); });
            }
            csk::HeapEntry heap[kMost];
            csk::gather_knn(lib.view, qs[j], k, kSceneRadius, heap,
                            [&](uint32_t, float d2) { a.push_back(std::bit_cast<uint32_t>(d2)); });
            uint32_t i[kMost];
            float d2[kMost];
            std::size_t const got = flann.nearest(qs[j], i, d2);
            for (std::size_t l = 0; l < got; ++l)
                b.push_back(std::bit_cast<uint32_t>(d2[l]));
            std::sort(a.begin(), a.end());
            std::sort(b.begin(), b.end());
            check(a == b,
                  "nanoflann and the library find different photons at pixel " + std::to_string(j));
            found += a.size();
        }
        check(found > 0, "no pixel finds a photon");
    }
    static std::vector<Query> const& pixels(Dist dist) {
        struct Image {
            std::vector<Query> q;
            explicit Image(Dist d) : q(image_points(d, kTile, kTile)) {}
        };
        return last<Image>(dist)->q;
    }
};

// Storing a pass from parallel host tasks, each filling its own block.
void store(benchmark::State& state, uint32_t n) {
    auto const in = last<Deposits>(kFloor, n);
    csk::Device const dev(csk::DeviceDesc{});
    csk::PhotonDeposits<RgbPhoton> pass(dev);
    measure(state, [&] {
        pass.clear();
        return seconds([&] {
            tbb::parallel_for(0u, (n + kBlock - 1) / kBlock,
                              [&](uint32_t b) { push_block(pass, *in, false, b); });
        });
    });
}

void build(benchmark::State& state, Dist dist, uint32_t n, Radii radii) {
    Sides s(dist, n, radii, kFound);
    auto const time = [&](auto& side) { return [&] { return side.build(radii, kFound); }; };
    std::vector<Rival> rivals{{"nanoflann", time(s.flann)}};
    if (radii == kOwn)
        rivals.push_back({"timed", time(s.timed)});
    measure(state, time(s.lib), rivals);
    state.counters["bytes"] = s.lib.bytes() / n; // per photon
}

// A callable that times a frame of f(side, q) over the queries.
template <class Side, class Q, class F>
auto lookups(Side const& side, std::vector<Q> const& q, F const& f) {
    return [&side, &q, f] { return frame(q.size(), [&](std::size_t j) { return f(side, q[j]); }); };
}

[[maybe_unused]] bool const registered = [] {
    benchmark::AddCustomContext("nanoflann", NANOFLANN_VERSION_STRING);
    for (uint32_t n : {100000u, 1000000u})
        add("store/n:" + std::to_string(n), [=](benchmark::State& s) { store(s, n); });
    for (Dist dist : {kFloor, kVolume})
        for (uint32_t n : {10000u, 100000u, 1000000u})
            for (Radii radii : {kOne, kOwn})
                add(std::string("build/") + kRadiiName[radii] + at(dist, n),
                    [=](benchmark::State& s) { build(s, dist, n, radii); });

    auto const gather = [](auto const& side, Query const& q) { return side.gather(q); };
    auto const nearest = [](auto const& side, Query const& q) { return side.nearest(q); };
    auto const pick = [](Lib const& side, Query const& q) { return side.pick(q); };
    auto const ray = [](Lib const& side, csk::RayQuery const& q) { return side.ray(q); };
    for (Dist dist : {kFloor, kVolume})
        for (uint32_t n : {100000u, 1000000u}) {
            for (uint32_t found : {kFound, kMost}) {
                std::string const of = "/global" + at(dist, n) + "/found:" + std::to_string(found);
                add("gather" + of, [=](benchmark::State& state) {
                    auto const s = last<Sides>(dist, n, kOne, found);
                    std::vector<Query> const& q = Sides::pixels(dist);
                    measure(state, lookups(s->lib, q, gather),
                            {{"nanoflann", lookups(s->flann, q, gather)}});
                });
                add("nearest" + of, [=](benchmark::State& state) {
                    auto const s = last<Sides>(dist, n, kOne, found);
                    std::vector<Query> const& q = Sides::pixels(dist);
                    measure(state, lookups(s->lib, q, nearest),
                            {{"nanoflann", lookups(s->flann, q, nearest)}});
                });
            }
            std::string const of = at(dist, n) + "/found:" + std::to_string(kFound);
            add("gather/knn" + of, [=](benchmark::State& state) {
                auto const s = last<Sides>(dist, n, kOwn, kFound);
                std::vector<Query> const& q = Sides::pixels(dist);
                measure(state, lookups(s->lib, q, gather),
                        {{"timed", lookups(s->timed, q, gather)}});
            });
            // Clipped to half the radius that finds k, as a hybrid renderer clips [CK20 6.1].
            add("gather/knn_clipped" + of, [=](benchmark::State& state) {
                float const clip = 0.5f * fixed_radius(dist, n, kFound);
                measure(state, lookups(last<Sides>(dist, n, kOwn, kFound)->lib, Sides::pixels(dist),
                                       [=](Lib const& side, Query q) {
                                           q.r = clip;
                                           return side.gather(q);
                                       }));
            });
            add("pick/knn" + of, [=](benchmark::State& state) {
                measure(state, lookups(last<Sides>(dist, n, kOwn, kFound)->lib, Sides::pixels(dist),
                                       pick));
            });
            if (dist == kVolume)
                add("rays/knn" + at(dist, n), [=](benchmark::State& state) {
                    static std::vector<csk::RayQuery> const q = image_rays(kTile, kTile);
                    auto const s = last<Sides>(dist, n, kOwn, kFound);
                    measure(state, lookups(s->lib, q, ray), {{"timed", lookups(s->timed, q, ray)}});
                });
        }
    return true;
}();

} // namespace
