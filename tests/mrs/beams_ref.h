// mr-sanders at 230e2ac, render/caustics/photon_beams.{h,cpp} and beam_gather.h: the beam
// BVH's build and its time widths, verbatim, for the parity test. Left out: the gather, and
// the PhotonBeam fields only it reads. Adapted: csk's copies of sanders/math, bvh::new_scene
// inlined (compact off), and tbb::parallel_for's range run whole (each width is its own).
#pragma once

#include <causticskit/math.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <embree4/rtcore.h>
#include <utility>
#include <vector>

CSK_API_NAMESPACE_BEGIN
namespace mrs {

using csk::Vec3f;

inline constexpr int kCausticNp = 16;

struct PhotonTime {
    float t = 0.0f;
    float h = 1.0f;
};

// One photon beam: the segment [p0, p1] a photon traversed inside a medium
struct PhotonBeam {
    Vec3f p0;
    Vec3f p1;
    float radius;
};

struct Bounds3f {
    Vec3f lo, hi;
};

// The box a beam's kernel reaches.
inline Bounds3f beam_bounds(PhotonBeam const& b) {
    Vec3f const r{b.radius, b.radius, b.radius};
    return {min(b.p0, b.p1) - r, max(b.p0, b.p1) + r};
}

inline void beam_bounds_cb(RTCBoundsFunctionArguments const* args) {
    auto const* beams = static_cast<PhotonBeam const*>(args->geometryUserPtr);
    Bounds3f const b = beam_bounds(beams[args->primID]);
    args->bounds_o->lower_x = b.lo.x;
    args->bounds_o->lower_y = b.lo.y;
    args->bounds_o->lower_z = b.lo.z;
    args->bounds_o->upper_x = b.hi.x;
    args->bounds_o->upper_y = b.hi.y;
    args->bounds_o->upper_z = b.hi.z;
}

// The M timed beams of other photons nearest a point, by their distance from it.
struct BeamNeighbours {
    struct Near {
        float d2, t;
    };
    PhotonBeam const* beams;
    PhotonTime const* times;
    uint8_t const* timed;
    Vec3f at;
    float time; // the asking beam's photon's, which its own chunks share
    Near* near; // M of them
    int M;
    int k = 0;
};

inline bool beam_neighbour_cb(RTCPointQueryFunctionArguments* args) {
    auto& n = *static_cast<BeamNeighbours*>(args->userPtr);
    PhotonBeam const& b = n.beams[args->primID];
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

class PhotonBeamBvh {
  public:
    PhotonBeamBvh() = default;
    ~PhotonBeamBvh() { release_(); }
    PhotonBeamBvh(PhotonBeamBvh const&) = delete;
    PhotonBeamBvh& operator=(PhotonBeamBvh const&) = delete;

    void build(RTCDevice device, std::vector<PhotonBeam> beams, std::vector<PhotonTime> times,
               float max_radius) {
        release_();
        device_ = device;
        beams_ = std::move(beams);
        times_ = std::move(times);
        if (beams_.empty() || !device_) {
            scene_ = nullptr;
            return;
        }

        scene_ = rtcNewScene(device_);
        rtcSetSceneBuildQuality(scene_, RTC_BUILD_QUALITY_HIGH);
        RTCGeometry geom = rtcNewGeometry(device_, RTC_GEOMETRY_TYPE_USER);
        rtcSetGeometryUserPrimitiveCount(geom, static_cast<unsigned>(beams_.size()));
        rtcSetGeometryUserData(geom, beams_.data());
        rtcSetGeometryBoundsFunction(geom, beam_bounds_cb, nullptr);
        rtcCommitGeometry(geom);
        rtcAttachGeometry(scene_, geom);
        rtcReleaseGeometry(geom);
        rtcCommitScene(scene_);
        if (!times_.empty())
            set_time_radii_(max_radius);
    }

    std::vector<PhotonTime> const& times() const { return times_; }

  private:
    void release_() {
        if (scene_) {
            rtcReleaseScene(scene_);
            scene_ = nullptr;
        }
    }

    // A timed beam's time kernel as a surface photon's (PhotonMap::build): the Np nearest in
    // time, its own photon's included, of its photon and the M timed beams of other photons
    // nearest its middle, each with its mirror images.
    void set_time_radii_(float max_radius) {
        std::vector<uint8_t> timed(beams_.size());
        uint32_t n_timed = 0;
        for (size_t i = 0; i < beams_.size(); ++i)
            n_timed += timed[i] = times_[i].h < 1.0f;
        int const M = std::max(2 * kCausticNp, static_cast<int>(std::cbrt(double(n_timed))));
        int const kept = kCausticNp + 1;
        {
            std::vector<BeamNeighbours::Near> near(static_cast<size_t>(M));
            std::vector<float> dt(3 * static_cast<size_t>(M) + 3);
            for (size_t i = 0; i != beams_.size(); ++i) {
                if (!timed[i])
                    continue;
                PhotonBeam const& b = beams_[i];
                PhotonTime& t = times_[i];
                BeamNeighbours n{beams_.data(),
                                 times_.data(),
                                 timed.data(),
                                 0.5f * (b.p0 + b.p1),
                                 t.t,
                                 near.data(),
                                 M};
                RTCPointQuery q;
                q.x = n.at.x;
                q.y = n.at.y;
                q.z = n.at.z;
                q.radius = max_radius;
                q.time = 0.0f;
                RTCPointQueryContext ctx;
                rtcInitPointQueryContext(&ctx);
                rtcPointQuery(scene_, &q, &ctx, beam_neighbour_cb, &n);
                // Too few to see a time: the whole shutter.
                t.h = 1.0f;
                if (n.k + 1 < kept)
                    continue;
                dt[0] = 0.0f;
                dt[1] = 2.0f * t.t;
                dt[2] = 2.0f - 2.0f * t.t;
                for (int j = 0; j < n.k; ++j) {
                    float const tj = near[size_t(j)].t;
                    dt[size_t(3 * j + 3)] = std::abs(tj - t.t);
                    dt[size_t(3 * j + 4)] = tj + t.t;
                    dt[size_t(3 * j + 5)] = 2.0f - tj - t.t;
                }
                std::nth_element(dt.begin(), dt.begin() + kept - 1, dt.begin() + 3 * n.k + 3);
                t.h = std::min(*std::max_element(dt.begin(), dt.begin() + kept), 1.0f);
            }
        }
    }

    RTCDevice device_ = nullptr; // borrowed
    RTCScene scene_ = nullptr;   // owned
    std::vector<PhotonBeam> beams_;
    std::vector<PhotonTime> times_;
};

} // namespace mrs
CSK_API_NAMESPACE_END
