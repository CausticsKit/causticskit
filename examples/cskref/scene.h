// cskref's scene, C1 of PLAN.md 9: a point light under a tilted rectangular mirror, above a
// diffuse floor at z = 0, and the exact irradiance of the mirror's caustic on the floor.
// This is what a renderer already has (rays and surfaces); none of it is the library's.
#pragma once

#include <causticskit/math.h>

#include <cmath>

CSK_NAMESPACE_USE

namespace cskref {

using csk::Vec3f;

inline Vec3f normalize(Vec3f v) {
    return v / csk::length(v);
}

enum class Surface { None, Mirror, Floor };

struct Hit {
    Surface surface = Surface::None;
    float t = 0.0f;
};

struct Scene {
    Vec3f light{0.0f, 0.0f, 1.0f};
    float intensity = 1.0f; // W/sr in every direction, so its power is 4 pi I
    // The mirror: its centre and half edges, tilted by 10 degrees about y, and its reflectance.
    Vec3f centre{0.0f, 0.0f, 1.25f};
    Vec3f u{0.5f * std::cos(csk::pi<float> / 18.0f), 0.0f, 0.5f * std::sin(csk::pi<float> / 18.0f)};
    Vec3f v{0.0f, 0.5f, 0.0f};
    float reflectance = 0.9f;
    float albedo = 0.5f; // the floor's, Lambertian
    Vec3f normal = normalize(cross(u, v));
    // A plane mirror reflects the light's rays as if they left its image, the light mirrored
    // in the mirror's plane, weighted by the reflectance (the image method: Allen & Berkley
    // 1979 sec. I.A, eq. 10).
    Vec3f image = light - normal * (2.0f * dot(light - centre, normal));

    // Whether p, in the mirror's plane, lies on the mirror.
    bool on_mirror(Vec3f p) const {
        Vec3f const q = p - centre;
        return std::abs(dot(q, u)) <= dot(u, u) && std::abs(dot(q, v)) <= dot(v, v);
    }

    // The nearest surface along o + t d, t > 0, other than `from`, which the ray leaves.
    Hit intersect(Vec3f o, Vec3f d, Surface from) const {
        Hit h;
        if (from != Surface::Floor && d.z < 0.0f)
            h = {Surface::Floor, -o.z / d.z};
        float const t = dot(centre - o, normal) / dot(d, normal);
        if (from != Surface::Mirror && t > 0.0f && (h.surface == Surface::None || t < h.t) &&
            on_mirror(o + d * t))
            h = {Surface::Mirror, t};
        return h;
    }

    // The caustic's irradiance at x on the floor: R I cos / d^2 from the image where the line
    // between them crosses the mirror, else 0.
    float irradiance(Vec3f x) const {
        Vec3f const d = x - image;
        float const t = dot(centre - image, normal) / dot(d, normal);
        if (!(t > 0.0f && t < 1.0f) || !on_mirror(image + d * t))
            return 0.0f;
        float const d2 = dot(d, d);
        return reflectance * intensity * (-d.z / std::sqrt(d2)) / d2;
    }
};

} // namespace cskref
