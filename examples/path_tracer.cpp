// A small path tracer whose caustics come from a photon map: the code that
// docs/tutorials/path-tracer.md walks through. A glass ball and a matte ball stand on a floor
// under a small lamp. Path tracing reaches the light the glass focuses only by chance, so photons
// carry it, and every other path stays the path tracer's. Usage: example_path_tracer [passes
// [pt]], `pt` rendering by path tracing alone, to compare.
#include <causticskit/causticskit.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include "util.h"

namespace {

using csk::Vec3f;
using Photons = csk::PhotonMapView<csk::RgbPhoton>;
using Block = csk::PhotonDeposits<csk::RgbPhoton>::Block;

constexpr float kPi = csk::pi<float>;
constexpr uint32_t kWidth = 640, kHeight = 480;
constexpr int kMaxBounces = 32; // far above what a path here reaches: the cut is negligible

// ------------------------------------------------------------------- the renderer's own parts

enum class Kind { None, Matte, Glass, Lamp };

struct Sphere {
    Vec3f centre;
    float radius;
    Kind kind;
    Vec3f albedo;
};
constexpr Sphere kSpheres[] = {
    {{0.0f, 0.0f, 1.0f}, 1.0f, Kind::Glass, {}},
    {{2.1f, 1.6f, 0.7f}, 0.7f, Kind::Matte, {0.75f, 0.25f, 0.2f}},
    {{-2.5f, -1.0f, 5.0f}, 0.2f, Kind::Lamp, {}},
};
constexpr Sphere const& kLamp = kSpheres[2];
constexpr Vec3f kLampRadiance{400.0f, 380.0f, 340.0f};
constexpr Vec3f kFloorAlbedo{0.7f, 0.7f, 0.7f}; // the floor is the plane z = 0
constexpr float kIor = 1.5f;

Vec3f normalize(Vec3f v) {
    return v / csk::length(v);
}

struct Hit {
    Kind kind = Kind::None;
    float t = std::numeric_limits<float>::infinity();
    Vec3f p, n; // n faces out of a sphere
    Vec3f albedo;
};

// The nearest surface along o + t d.
Hit intersect(Vec3f o, Vec3f d) {
    Hit h;
    if (d.z < 0.0f && o.z > 0.0f)
        h = {Kind::Matte, -o.z / d.z, {}, {0.0f, 0.0f, 1.0f}, kFloorAlbedo};
    for (Sphere const& s : kSpheres) {
        Vec3f const oc = o - s.centre;
        float const b = dot(oc, d), disc = b * b - dot(oc, oc) + s.radius * s.radius;
        if (disc < 0.0f)
            continue;
        float const root = std::sqrt(disc), eps = 1e-4f; // past the surface the ray left
        float const t = -b - root > eps ? -b - root : -b + root;
        if (t > eps && t < h.t)
            h = {s.kind, t, {}, (o + d * t - s.centre) / s.radius, s.albedo};
    }
    h.p = o + d * h.t;
    return h;
}

// A matte surface's BSDF for light arriving from wi: Lambert's.
Vec3f bsdf(Hit const& h, Vec3f wi) {
    return dot(wi, h.n) > 0.0f ? h.albedo / kPi : Vec3f{};
}

// A direction about n with density cos / pi: Malley's method (pbrt-v4 SampleCosineHemisphere),
// over a polar disc.
Vec3f sample_cosine(Vec3f n, float u1, float u2) {
    float const r = std::sqrt(u1), phi = 2.0f * kPi * u2;
    return csk::Frame(n).to_world({r * std::cos(phi), r * std::sin(phi), std::sqrt(1.0f - u1)});
}

// Glass: the ray reflects with Fresnel's probability (pbrt-v4 FrDielectric) and refracts
// otherwise, so a photon's weight stays 1, and a camera path's once it has left the ball
// [Vea97 5.2].
Vec3f scatter_glass(Vec3f d, Vec3f n, float u) {
    float cos_i = -dot(d, n), eta = 1.0f / kIor;
    if (cos_i < 0.0f) { // leaving the ball
        cos_i = -cos_i;
        n = -n;
        eta = kIor;
    }
    Vec3f const reflected = d + n * (2.0f * cos_i);
    float const sin2_t = eta * eta * (1.0f - cos_i * cos_i);
    if (sin2_t >= 1.0f)
        return reflected;
    float const cos_t = std::sqrt(1.0f - sin2_t);
    float const rs = (eta * cos_i - cos_t) / (eta * cos_i + cos_t);
    float const rp = (cos_i - eta * cos_t) / (cos_i + eta * cos_t);
    return u < 0.5f * (rs * rs + rp * rp) ? reflected : d * eta + n * (eta * cos_i - cos_t);
}

// The lamp's light that matte point h reflects, by one shadow ray: a direction uniform over the
// cone the lamp fills (pbrt-v4 SampleUniformCone), whose solid angle is 2 pi `cone`.
Vec3f direct(Hit const& h, util::Rng& rng) {
    Vec3f const to = kLamp.centre - h.p;
    float const s2 = kLamp.radius * kLamp.radius / dot(to, to);
    float const cone = s2 / (1.0f + std::sqrt(1.0f - s2));
    float const cos_t = 1.0f - rng.uniform() * cone, phi = 2.0f * kPi * rng.uniform();
    float const sin_t = std::sqrt(std::fmax(0.0f, 1.0f - cos_t * cos_t));
    Vec3f const wi =
        csk::Frame(normalize(to)).to_world({sin_t * std::cos(phi), sin_t * std::sin(phi), cos_t});
    if (intersect(h.p, wi).kind != Kind::Lamp)
        return {};
    return kLampRadiance * bsdf(h, wi) * (dot(wi, h.n) * 2.0f * kPi * cone);
}

// ------------------------------------------------------------------------------- the photons

// Photon i of pass k's n. It leaves the lamp with the lamp's power over n [Jen01c eq. 2.1],
// follows the glass, and is stored where it then lands on a matte surface: the caustic map's
// paths [Jen01c 2.1.5]. A photon that reaches a matte surface directly is dropped: next-event
// estimation already renders that light.
void trace_photon(uint32_t k, uint32_t i, uint32_t n, Block& block) {
    util::Rng rng(k, i);
    float const z = 1.0f - 2.0f * rng.uniform(), phi = 2.0f * kPi * rng.uniform();
    float const r = std::sqrt(std::fmax(0.0f, 1.0f - z * z));
    Vec3f const normal{r * std::cos(phi), r * std::sin(phi), z}; // a uniform point of the lamp
    Vec3f o = kLamp.centre + normal * kLamp.radius;
    Vec3f d = sample_cosine(normal, rng.uniform(), rng.uniform());
    // A Lambertian emitter's power is its radiance x pi x its area.
    float const area = 4.0f * kPi * kLamp.radius * kLamp.radius;
    Vec3f const flux = kLampRadiance * (kPi * area / static_cast<float>(n));
    for (int bounce = 0; bounce < kMaxBounces; ++bounce) {
        Hit const h = intersect(o, d);
        if (h.kind == Kind::Glass) {
            o = h.p;
            d = scatter_glass(d, h.n, rng.uniform());
            continue;
        }
        if (h.kind == Kind::Matte && bounce > 0)
            block.push({h.p}, {-d, flux}); // the direction it arrived from
        return;
    }
}

// ----------------------------------------------------------------------------- the path tracer

// The radiance arriving along the camera ray o + t d. With photons, the light that reaches a
// matte surface by specular bounces comes from the map, and the path tracer no longer counts it
// [Jen01c 2.4.3].
Vec3f radiance(Vec3f o, Vec3f d, util::Rng& rng, Photons const* photons) {
    Vec3f L{}, beta{1.0f};
    bool matte_before = false;   // the path has left a matte surface
    bool specular_bounce = true; // the last bounce was specular (true for the camera ray too)
    for (int bounce = 0; bounce < kMaxBounces; ++bounce) {
        Hit const h = intersect(o, d);
        if (h.kind == Kind::None)
            break;
        if (h.kind == Kind::Lamp) {
            // Seen directly or by specular bounces. From a matte surface, the shadow ray has
            // counted it, and from one by specular bounces the photons have.
            if (specular_bounce && !(photons && matte_before))
                L = L + beta * kLampRadiance;
            break;
        }
        o = h.p;
        if (h.kind == Kind::Glass) {
            d = scatter_glass(d, h.n, rng.uniform());
            specular_bounce = true;
            continue;
        }
        L = L + beta * direct(h, rng);
        if (photons) // w already includes 1 / (pi r^2), and the BSDF takes no cosine
            csk::gather(*photons, csk::Query{h.p}, csk::Kernel::Uniform, [&](uint32_t i, float w) {
                L = L + beta * bsdf(h, (*photons)[i].dir) * (*photons)[i].flux * w;
            });
        d = sample_cosine(h.n, rng.uniform(), rng.uniform());
        beta = beta * h.albedo; // BSDF x cos / pdf
        matte_before = true;
        specular_bounce = false;
    }
    return L;
}

} // namespace

int main(int argc, char** argv) {
    auto const passes = static_cast<uint32_t>(argc > 1 ? std::max(1, std::atoi(argv[1])) : 64);
    bool const use_photons = !(argc > 2 && !std::strcmp(argv[2], "pt"));
    uint32_t const block_size = 1u << 12, blocks = 1u << 8; // 2^20 photons leave the lamp a pass
    float const r0 = 0.04f; // the first pass's lookup radius: about three pixels on the floor

    csk::Device const dev{csk::DeviceDesc()};
    csk::PhotonDeposits<csk::RgbPhoton> deposits(dev);
    csk::PhotonMap map(dev);

    Vec3f const eye{0.6f, -7.5f, 3.2f};
    Vec3f const forward = normalize(Vec3f{0.6f, 0.0f, 0.5f} - eye);
    Vec3f const right = normalize(cross(forward, Vec3f{0.0f, 0.0f, 1.0f}));
    Vec3f const up = cross(right, forward);
    float const tan_half = 0.36f / kHeight; // of half the vertical field of view, over its pixels

    std::vector<Vec3f> image(kWidth * kHeight);
    for (uint32_t k = 0; k < passes; ++k) {
        Photons photons;
        if (use_photons) {
            // 1. Trace the pass's photons. Each task fills its own block.
            util::parallel_for(blocks, [&](uint32_t b) {
                auto block = deposits.block(b);
                for (uint32_t i = b * block_size; i < (b + 1) * block_size; ++i)
                    trace_photon(k, i, blocks * block_size, block);
            });
            // 2. Build the map. The radius shrinks pass by pass, so the average converges [KZ11].
            if (!map.build(deposits, csk::Radius::global(r0, 2.0f / 3.0f, k)))
                return util::fail(dev);
            photons = map.view<csk::RgbPhoton>();
        }
        // 3. One camera path a pixel, which looks the map up from any thread.
        util::parallel_for(kHeight, [&](uint32_t y) {
            for (uint32_t x = 0; x < kWidth; ++x) {
                util::Rng rng(k | 1u << 31, y * kWidth + x); // apart from the photons' streams
                float const sx = 2.0f * (static_cast<float>(x) + rng.uniform()) - kWidth;
                float const sy = 2.0f * (static_cast<float>(y) + rng.uniform()) - kHeight;
                Vec3f const d = normalize(forward + (right * sx + up * sy) * tan_half);
                Vec3f const L = radiance(eye, d, rng, use_photons ? &photons : nullptr);
                image[y * kWidth + x] = image[y * kWidth + x] + L / static_cast<float>(passes);
            }
        });
    }
    char const* const path = use_photons ? "path_tracer.pfm" : "path_tracer_pt.pfm";
    std::printf("%u passes: %s\n", passes, path);
    return util::write_pfm(path, image, kWidth, kHeight) ? 0 : 1;
}
