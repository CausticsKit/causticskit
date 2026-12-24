// SPPM benchmarks: the build and the lookups of one iteration in the library's two styles
// (visible points and photon storing). The baseline is pbrt-v4's grid of visible points.
#include <causticskit/causticskit.hpp>

#include <algorithm>
#include <benchmark/benchmark.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>
#include <tbb/parallel_for.h>
#include <type_traits>
#include <vector>

#include "baselines.h"
#include "frame.h"
#include "photons.h"

CSK_NAMESPACE_USE

namespace {

using namespace bench;
using csk::Kernel;
using csk::Vec3f;

// Records sized as pbrt-v4's: an SPPMPixel pointer per visible point (8 bytes), and a direction
// and a four-wavelength beta per photon (SPPMPhoton, 28 bytes).
using VisiblePoint = uint64_t;
struct SppmPhoton {
    Vec3f wi;
    float beta[4];
};
static_assert(sizeof(SppmPhoton) == 28);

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

// One iteration's visible points, in pixel order, and its photons, in trace order.
struct Iteration {
    std::vector<baseline::GridPoint> vp;
    std::vector<Vec3f> ph;
    uint32_t pixels = 0; // the film's pixel count, which sizes the grid's table

    // An empty path makes a synthetic iteration: one visible point per pixel on the floor and a
    // million photons, half of them above the floor as if on a caster. A quarter of the points
    // keep three times the radius, as points that no photon reached. Any other path is a dump
    // (bench/README.md): (x, y, z, r) per visible point in <path>.vp, (x, y, z) in <path>.ph.
    explicit Iteration(std::string const& path) {
        if (path.empty()) {
            pixels = kPixels;
            float const r = fixed_radius(kFloor, 1000000, kFound);
            for (csk::Query const& q : image_points(kFloor, kTile, kTile))
                vp.push_back({q.x, q.x.y < 0.25f ? 3.0f * r : r});
            for (csk::Deposit const& d : Deposits(kFloor, 1000000).d)
                ph.push_back({d.pos.x, d.pos.y, ph.size() % 2 ? 0.5f : 0.0f});
            return;
        }
        std::vector<float> const v = floats(path + ".vp"), p = floats(path + ".ph");
        for (std::size_t i = 0; i + 4 <= v.size(); i += 4)
            if (std::isfinite(v[i + 3]) && v[i + 3] > 0.0f)
                vp.push_back({{v[i], v[i + 1], v[i + 2]}, v[i + 3]});
        for (std::size_t i = 0; i + 3 <= p.size(); i += 3)
            ph.push_back({p[i], p[i + 1], p[i + 2]});
        if (char const* n = std::getenv("CSK_BENCH_SPPM_PIXELS"))
            pixels = static_cast<uint32_t>(std::strtoul(n, nullptr, 10));
    }
};

// The visible-points style: the map holds the visible points, and each photon looks them up.
struct VisiblePoints {
    using Record = VisiblePoint;
    static csk::Radius radius() { return csk::Radius::deposited(); }
    static void push(csk::PhotonDeposits<Record>::Block& block, Iteration const& d, uint32_t i) {
        block.push({d.vp[i].p, d.vp[i].r}, i);
    }
    static std::size_t stored(Iteration const& d) { return d.vp.size(); }
    static std::size_t lookups(Iteration const& d) { return d.ph.size(); }
    static csk::Query query(Iteration const& d, std::size_t j) { return {d.ph[j]}; }
    static float value(Record) { return 1.0f; }
};
// The photon-storing style: the map holds the photons, and each visible point looks them up.
struct PhotonStoring {
    using Record = SppmPhoton;
    static csk::Radius radius() { return csk::Radius::per_query(); }
    static void push(csk::PhotonDeposits<Record>::Block& block, Iteration const& d, uint32_t i) {
        block.push({d.ph[i]}, {{0.f, 0.f, 1.f}, {1.f, 1.f, 1.f, 1.f}});
    }
    static std::size_t stored(Iteration const& d) { return d.ph.size(); }
    static std::size_t lookups(Iteration const& d) { return d.vp.size(); }
    static csk::Query query(Iteration const& d, std::size_t j) {
        return {d.vp[j].p, 0.0f, d.vp[j].r};
    }
    static float value(Record const& r) { return r.beta[0]; }
};

template <class Style> class Map {
  public:
    explicit Map(std::shared_ptr<Iteration const> d) : d_(std::move(d)), pass_(dev_) { build(); }

    // Stores the pass, then returns the seconds of the build.
    double build() {
        auto const n = static_cast<uint32_t>(Style::stored(*d_));
        tbb::parallel_for(0u, (n + kBlock - 1) / kBlock, [&](uint32_t b) {
            auto block = pass_.block(b);
            for (uint32_t i = b * kBlock; i < std::min(n, (b + 1) * kBlock); ++i)
                Style::push(block, *d_, i);
        });
        bool ok = false;
        double const t = seconds([&] { ok = map_.build(pass_, Style::radius()); });
        check(ok, "the build failed");
        view_ = map_.view<typename Style::Record>();
        return t;
    }
    std::size_t lookups() const { return Style::lookups(*d_); }
    float lookup(std::size_t j) const {
        float sum = 0.0f;
        csk::gather(view_, Style::query(*d_, j), Kernel::Uniform,
                    [&](uint32_t i, float w) { sum += w * Style::value(view_[i]); });
        return sum;
    }
    uint32_t found(std::size_t j) const {
        uint32_t n = 0;
        csk::gather(view_, Style::query(*d_, j), Kernel::Uniform, [&](uint32_t, float) { ++n; });
        return n;
    }

  private:
    std::shared_ptr<Iteration const> d_;
    csk::Device dev_{csk::DeviceDesc{}};
    csk::PhotonDeposits<typename Style::Record> pass_;
    csk::PhotonMap map_{dev_};
    csk::PhotonMapView<typename Style::Record> view_;
};

// The baseline: pbrt-v4's grid of the visible points, which each photon looks up.
class Grid {
  public:
    explicit Grid(std::shared_ptr<Iteration const> d) : d_(std::move(d)) {
        check(d_->pixels >= d_->vp.size(),
              "CSK_BENCH_SPPM_PIXELS must be the film's pixel count, the grid's table's size");
        build();
    }
    double build() {
        return seconds([&] { grid_.build(d_->vp, d_->pixels); });
    }
    std::size_t lookups() const { return d_->ph.size(); }
    float lookup(std::size_t j) const {
        float sum = 0.0f;
        gather(d_->ph[j], [&](uint32_t, float w) { sum += w; });
        return sum;
    }
    // Counts distinct points, because the grid may list a point more than once (SppmGrid::walk).
    uint32_t found(std::size_t j) const {
        std::vector<uint32_t> v;
        gather(d_->ph[j], [&](uint32_t i, float) { v.push_back(i); });
        std::sort(v.begin(), v.end());
        return static_cast<uint32_t>(std::unique(v.begin(), v.end()) - v.begin());
    }

  private:
    // Calls visit(index, weight) for each visible point whose ball contains x. The ball is open,
    // as the library's is, so that both sides find the same pairs. pbrt's is closed.
    template <class Visit> void gather(Vec3f x, Visit const& visit) const {
        grid_.walk(x, [&](baseline::GridPoint const& v) {
            float const d2 = length_squared(v.p - x);
            if (d2 < v.r * v.r)
                visit(static_cast<uint32_t>(&v - d_->vp.data()),
                      csk::kernel(Kernel::Uniform, 1.0f, d2, v.r));
        });
    }
    std::shared_ptr<Iteration const> d_;
    baseline::SppmGrid grid_;
};

struct Sides {
    Map<VisiblePoints> visible_points;
    Map<PhotonStoring> photon_storing;
    Grid grid;
    double found = 0.0; // pairs of a photon and a visible point, per photon

    explicit Sides(std::string const& path)
        : visible_points(last<Iteration>(path)), photon_storing(last<Iteration>(path)),
          grid(last<Iteration>(path)) {
        uint64_t pairs = 0;
        for (std::size_t j = 0; j < grid.lookups(); ++j) {
            uint32_t const n = visible_points.found(j);
            check(n == grid.found(j), "the grid and the library find different pairs");
            pairs += n;
        }
        check(pairs > 0, "no photon finds a visible point");
        uint64_t stored = 0;
        for (std::size_t j = 0; j < photon_storing.lookups(); ++j)
            stored += photon_storing.found(j);
        check(stored == pairs, "the library's two styles find different pairs");
        found = static_cast<double>(pairs) / static_cast<double>(grid.lookups());
    }
};

[[maybe_unused]] bool const registered = [] {
    std::vector<std::string> paths{""};
    if (char const* dir = std::getenv("CSK_BENCH_SPPM_DIR")) { // every <name>.vp in it
        std::error_code ec;
        for (std::filesystem::directory_iterator it(dir, ec), end; !ec && it != end;
             it.increment(ec))
            if (it->path().extension() == ".vp")
                paths.push_back((it->path().parent_path() / it->path().stem()).string());
        std::sort(paths.begin(), paths.end());
    }
    for (std::string const& path : paths) {
        std::string const of =
            path.empty() ? "synthetic" : std::filesystem::path(path).filename().string();
        add("sppm/build/" + of, [=](benchmark::State& state) {
            Sides s(path);
            auto const time = [](auto& side) { return [&side] { return side.build(); }; };
            measure(state, time(s.visible_points),
                    {{"photon_storing", time(s.photon_storing)}, {"grid", time(s.grid)}});
        });
        add("sppm/lookup/" + of, [=](benchmark::State& state) {
            auto const s = last<Sides>(path);
            auto const time = [](auto const& side) {
                return [&side] {
                    return frame(side.lookups(), [&](std::size_t j) { return side.lookup(j); });
                };
            };
            measure(state, time(s->visible_points),
                    {{"photon_storing", time(s->photon_storing)}, {"grid", time(s->grid)}});
            state.counters["found"] = s->found;
        });
    }
    return true;
}();

} // namespace
