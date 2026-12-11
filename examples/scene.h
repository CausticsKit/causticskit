// The examples' scene, S0: a point light under a tilted mirror, above a diffuse floor at z = 0. The
// mirror throws a caustic on the floor, seen from above: a pixel is a point of the floor. The
// host's part, which the library leaves to it: the scene, the photon walk and the image.
#pragma once

#include <causticskit/causticskit.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

namespace scene {

using csk::Vec3f;

inline constexpr uint32_t kRes = 256, kPixels = kRes * kRes; // over 8 x 8 of floor

// SplitMix64 (Steele, Lea & Flood 2014): photon i of pass k draws its own numbers.
struct Rng {
    uint64_t s;
    CSK_HD Rng(uint32_t k, uint32_t i) : s((uint64_t{k} << 32) ^ i) {}
    CSK_HD float uniform() {
        uint64_t z = (s += 0x9e3779b97f4a7c15u);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9u;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebu;
        return static_cast<float>((z ^ (z >> 31)) >> 40) * 0x1p-24f;
    }
};

struct Scene {
    Vec3f light{0.0f, 0.0f, 1.0f};
    float intensity = 1.0f; // W/sr in every direction
    // The mirror: centre, half edges (tilted 10 degrees about y), normal and reflectance.
    Vec3f centre{0.0f, 0.0f, 1.25f};
    Vec3f u{0.49240388f, 0.0f, 0.08682409f}, v{0.0f, 0.5f, 0.0f};
    Vec3f normal{-0.17364818f, 0.0f, 0.98480775f};
    float reflectance = 0.9f;
    float albedo = 0.5f; // the floor's, Lambertian

    CSK_HD float power() const { return 4.0f * csk::pi<float> * intensity; }

    // A direction uniform over the sphere (pbrt-v4 SampleUniformSphere), pdf 1 / (4 pi).
    CSK_HD static Vec3f uniform_sphere(float u1, float u2) {
        float const z = 1.0f - 2.0f * u1, r = std::sqrt(std::fmax(0.0f, 1.0f - z * z));
        float const phi = 2.0f * csk::pi<float> * u2;
        return {r * std::cos(phi), r * std::sin(phi), z};
    }

    // A photon leaving the light along d with `flux`: stored where it reaches the floor by the
    // mirror, as store(position, direction to where it came from, flux). Photons that miss the
    // mirror light the floor directly, which is the path tracer's to render.
    template <class Store> CSK_HD void walk(Vec3f d, Vec3f flux, Store&& store) const {
        float const t = csk::dot(centre - light, normal) / csk::dot(d, normal);
        Vec3f const p = light + d * t, q = p - centre;
        if (!(t > 0.0f) || std::fabs(csk::dot(q, u)) > csk::dot(u, u) ||
            std::fabs(csk::dot(q, v)) > csk::dot(v, v))
            return;
        Vec3f const r = d - normal * (2.0f * csk::dot(d, normal));
        if (r.z < 0.0f)
            store(p + r * (-p.z / r.z), -r, flux * reflectance);
    }

    // Photon i of pass k's n: uniform over the sphere, with the light's power over n
    // [Jen01c eq. 2.1].
    template <class Store>
    CSK_HD void emit(uint32_t k, uint32_t i, uint32_t n, Store&& store) const {
        Rng rng(k, i);
        float const u1 = rng.uniform(), u2 = rng.uniform();
        walk(uniform_sphere(u1, u2), Vec3f(power() / static_cast<float>(n)), store);
    }

    // The floor point pixel i sees, rows bottom to top.
    CSK_HD static Vec3f pixel(uint32_t i) {
        float const s = 8.0f / kRes;
        return {-2.5f + (static_cast<float>(i % kRes) + 0.5f) * s,
                -4.0f + (static_cast<float>(i / kRes) + 0.5f) * s, 0.0f};
    }
};

// Prints the device's error; main's exit code.
inline int fail(csk::Device const& d) {
    std::string m;
    d.error(&m);
    std::fprintf(stderr, "%s\n", m.c_str());
    return 1;
}

// A little-endian PFM, rows bottom to top.
inline bool write_pfm(char const* path, std::vector<Vec3f> const& img) {
    std::ofstream f(path, std::ios::binary);
    f << "PF\n" << kRes << ' ' << kRes << "\n-1.0\n";
    f.write(reinterpret_cast<char const*>(img.data()),
            static_cast<std::streamsize>(img.size() * sizeof(Vec3f)));
    f.close();
    return !f.fail();
}

} // namespace scene
