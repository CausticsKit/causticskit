// CPU photon beam benchmarks [Jar11 7.3]: building a pass's beam map, and a frame of camera
// rays. The baseline is Embree's curves.
#include "beams.h"

#include <causticskit/causticskit.hpp>

#include <algorithm>
#include <benchmark/benchmark.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <embree4/rtcore.h>
#include <string>
#include <vector>

#include "frame.h"

CSK_NAMESPACE_USE

namespace {

using namespace bench;
using csk::RgbBeam;
using csk::Vec3f;
using csk::beam::Header;
using Windows = std::vector<csk::beam::Query>;

// The fog: isotropic, albedo 1, with sigma_cull at half of sigma_t.
csk::HgMedium const kFog{Vec3f(0.5f), Vec3f(0.5f), 0.0f, 0.25f};

struct Beams {
    std::vector<Header> h;
    std::vector<RgbBeam> rec;
    explicit Beams(uint32_t n) : h(beams(n)), rec(n, kBeam) {}
};

struct Found {
    Vec3f sum;
    uint32_t n = 0;
    void add(RgbBeam const& b, csk::beam::Hit const& h, csk::beam::Query const& q, float kt) {
        sum = sum + kFog(b, h, q) * kt;
        ++n;
    }
};
Found operator+(Found const& a, Found const& b) {
    return {a.sum + b.sum, a.n + b.n};
}

class Lib {
  public:
    explicit Lib(uint32_t n) : in_(last<Beams>(n)), pass_(dev_, {.capacity = n}) { build(); }

    // Fills the pass, then returns the seconds of the build.
    double build() {
        auto const n = static_cast<uint32_t>(in_->h.size());
        for (uint32_t b = 0; b * kBlock < n; ++b) {
            auto block = pass_.block(b);
            for (uint32_t i = b * kBlock; i < std::min(n, (b + 1) * kBlock); ++i)
                block.push(in_->h[i], in_->rec[i]);
        }
        bool ok = false;
        double const t = seconds([&] { ok = map_.build(pass_); });
        check(ok, "the build failed");
        view_ = map_.view<RgbBeam>();
        return t;
    }
    Found operator()(csk::beam::Query const& q) const {
        Found f;
        map_.gather(
            q, [&](uint32_t i, csk::beam::Hit const& h, float kt) { f.add(view_[i], h, q, kt); });
        return f;
    }

  private:
    std::shared_ptr<Beams const> in_;
    csk::Device dev_{csk::DeviceDesc{}};
    csk::BeamDeposits<RgbBeam> pass_;
    csk::BeamMap map_{dev_};
    csk::BeamMapView<RgbBeam> view_;
};

// The Embree baseline, as a host with Embree would do it: each beam is a flat linear curve (a
// ribbon facing the ray), and a filter records each hit and rejects it so that the ray goes on.
class Embree {
  public:
    explicit Embree(uint32_t n) : in_(last<Beams>(n)), dev_(rtcNewDevice(nullptr)) { build(); }
    Embree(Embree const&) = delete;
    Embree& operator=(Embree const&) = delete;
    ~Embree() {
        rtcReleaseScene(scene_);
        rtcReleaseDevice(dev_);
    }

    // Fills the vertex buffers, then returns the seconds of the build.
    double build() {
        rtcReleaseScene(scene_);
        scene_ = rtcNewScene(dev_);
        auto const n = in_->h.size();
        RTCGeometry const g = rtcNewGeometry(dev_, RTC_GEOMETRY_TYPE_FLAT_LINEAR_CURVE);
        auto* const v = static_cast<float*>(rtcSetNewGeometryBuffer(
            g, RTC_BUFFER_TYPE_VERTEX, 0, RTC_FORMAT_FLOAT4, 4 * sizeof(float), 2 * n));
        auto* const first = static_cast<uint32_t*>(rtcSetNewGeometryBuffer(
            g, RTC_BUFFER_TYPE_INDEX, 0, RTC_FORMAT_UINT, sizeof(uint32_t), n));
        for (std::size_t i = 0; i < n; ++i) {
            Header const& h = in_->h[i];
            float const ends[] = {h.p0.x, h.p0.y, h.p0.z, h.radius,
                                  h.p1.x, h.p1.y, h.p1.z, h.radius};
            std::copy_n(ends, 8, v + 8 * i);
            first[i] = static_cast<uint32_t>(2 * i);
        }
        double const t = seconds([&] {
            rtcCommitGeometry(g);
            rtcAttachGeometry(scene_, g);
            rtcReleaseGeometry(g);
            rtcCommitScene(scene_);
        });
        check(rtcGetDeviceError(dev_) == RTC_ERROR_NONE, "Embree's build failed");
        return t;
    }
    Found operator()(csk::beam::Query const& q) const {
        Ray r{{}, *this, q, {}};
        rtcInitRayQueryContext(&r.context);
        RTCOccludedArguments a;
        rtcInitOccludedArguments(&a);
        a.context = &r.context;
        a.flags = RTC_RAY_QUERY_FLAG_INVOKE_ARGUMENT_FILTER;
        a.feature_mask = static_cast<RTCFeatureFlags>(
            RTC_FEATURE_FLAG_FLAT_LINEAR_CURVE | RTC_FEATURE_FLAG_FILTER_FUNCTION_IN_ARGUMENTS);
        a.filter = [](RTCFilterFunctionNArguments const* f) {
            Ray& ray = *reinterpret_cast<Ray*>(f->context);
            Beams const& in = *ray.of.in_;
            uint32_t const i = RTCHitN_primID(f->hit, f->N, 0);
            if (csk::beam::Hit h; csk::beam::hit(in.h[i], ray.q, h))
                ray.found.add(in.rec[i], h, ray.q, 1.0f);
            f->valid[0] = 0;
        };
        RTCRay ray{};
        ray.org_x = q.origin.x, ray.org_y = q.origin.y, ray.org_z = q.origin.z;
        ray.dir_x = q.dir.x, ray.dir_y = q.dir.y, ray.dir_z = q.dir.z;
        ray.tnear = q.t_near, ray.tfar = q.t_far;
        ray.mask = ~0u;
        rtcOccluded1(scene_, &ray, &a);
        return r.found;
    }

  private:
    struct Ray { // the context comes first: Embree hands the filter a pointer to it
        RTCRayQueryContext context;
        Embree const& of;
        csk::beam::Query const& q;
        Found found;
    };
    std::shared_ptr<Beams const> in_;
    RTCDevice dev_;
    RTCScene scene_ = nullptr;
};

struct Sides {
    Windows const& w;
    Lib lib;
    Embree embree;
    double found; // mean beams a ray meets, sampled at every 97th ray

    explicit Sides(uint32_t n) : w(windows()), lib(n), embree(n), found(mean(lib)) {
        // A tolerance, because Embree skips a curve within twice its radius of the ray's origin
        // (EMBREE_CURVE_SELF_INTERSECTION_AVOIDANCE_FACTOR).
        check(std::abs(mean(embree) - found) <= 5e-3 * found,
              "Embree's rays find " + std::to_string(mean(embree)) + " beams, not " +
                  std::to_string(found));
    }

  private:
    static Windows const& windows() {
        static Windows const all = image_windows(kTile, kTile);
        return all;
    }
    template <class Side> double mean(Side const& side) const {
        uint64_t n = 0;
        for (std::size_t j = 0; j < w.size(); j += 97)
            n += side(w[j]).n;
        return static_cast<double>(n) * 97.0 / static_cast<double>(w.size());
    }
};

[[maybe_unused]] bool const registered = [] {
    for (uint32_t n : kBeams) {
        add("beams/build/n:" + std::to_string(n), [=](benchmark::State& state) {
            Sides s(n);
            measure(state, [&] { return s.lib.build(); },
                    {{"embree", [&] { return s.embree.build(); }}});
        });
        add("beams/rays/n:" + std::to_string(n), [=](benchmark::State& state) {
            auto const s = last<Sides>(n);
            auto const time = [&](auto const& side) {
                return [&] {
                    return frame(s->w.size(), [&](std::size_t j) { return side(s->w[j]); });
                };
            };
            measure(state, time(s->lib), {{"embree", time(s->embree)}});
            state.counters["found"] = s->found;
        });
    }
    return true;
}();

} // namespace
