// The hybrid on S1, the area-light scene (s1.h): path tracing and photons combined by MIS
// [CK20 7.1]. Its checks are C3, the hybrid against path tracing on a glossy caustic, and C2,
// an IOR-1 sphere that must leave the hybrid's image unchanged.
#include <cmath>
#include <cstdio>
#include <vector>

#include "checks.h"

namespace cskref {

Image hybrid_image(csk::Device const& dev, S1 const& s, Component c, Sizes z, uint32_t seed,
                   Image* part) {
    csk::PhotonMap const map = [&] {
        Refusal const refusal(refused(seed)); // each seed is one pass
        return photon_map(dev, s, z.photons, seed);
    }();
    if (!map) { // without photons, path tracing's MIS weight is 1 [Vea97 9.2]
        if (CSKError const e = dev.error(); e != CSK_ERROR_OUT_OF_MEMORY && e != CSK_ERROR_CAPACITY)
            return {};
        ++faults.failed;
        return pt_image(s, c, Strategy::Mis, z.spp_caustic, seed, nullptr, part);
    }
    Photons const photons{map.view<csk::RgbPhoton>(), s.sensor_size / S1::kRes};
    return pt_image(s, c, Strategy::Mis, z.spp_caustic, seed, &photons, part);
}

bool sides_carry(S1 const& s, stats::Region r) {
    csk::Device const dev = new_device();
    double photons = 0.0, all = 0.0;
    for (uint32_t seed = 1; seed <= 4; ++seed) {
        Image part;
        Image const img = hybrid_image(dev, s, Component::Caustic, Sizes{}, seed, &part);
        if (img.empty())
            return false;
        photons += stats::sum(part, S1::kRes, r, 0);
        all += stats::sum(img, S1::kRes, r, 0);
    }
    double const share = photons / all; // NaN without a caustic
    bool const ok = share >= 0.2 && share <= 0.8;
    std::printf("photons carry %.3f of the hybrid's caustic%s\n", share,
                ok ? "" : ", outside [0.2, 0.8]: FAILED");
    return ok;
}

namespace {

std::vector<Estimator> c3_estimators(Sizes z) {
    S1 const s = S1::c3();
    csk::Device const dev = new_device();
    return {
        {"C3, hybrid",
         [=](uint32_t seed) { return hybrid_image(dev, s, Component::Caustic, z, seed); }},
        caustic_pt("C3, path tracing", s, z),
    };
}

// The pixels inside the square inscribed in the sphere's shadow.
stats::Region shadow_region(S1 const& s) {
    float const half = s.shadow_radius() / std::sqrt(2.0f), w = s.sensor_size / S1::kRes;
    float const x = s.centre.x - s.sensor.x, y = s.centre.y - s.sensor.y;
    auto const lo = [&](float c) { return static_cast<int>(std::ceil((c - half) / w)); };
    auto const hi = [&](float c) { return static_cast<int>(std::floor((c + half) / w)); };
    return {lo(x), lo(y), hi(x), hi(y)};
}

std::vector<Estimator> c2_estimators(Sizes z) {
    S1 const s = S1::c2();
    S1 without = s;
    without.has_sphere = false;
    csk::Device const dev = new_device();
    return {
        {"C2, hybrid",
         [=](uint32_t seed) { return hybrid_image(dev, s, Component::All, z, seed); }},
        {"C2, path tracing without the sphere",
         [=](uint32_t seed) {
             return pt_image(without, Component::Direct, Strategy::Light, z.spp_caustic, seed);
         }},
        caustic_pt("C2, path tracing of the caustic", s, z),
    };
}

} // namespace

int c3(Args args) {
    return run_checks("c3", args, c3_estimators,
                      {{"C3: the hybrid against path tracing", {{0, 1}}, {1}}},
                      stats::grid(S1::kRes, 8),
                      [](Sizes) { return sides_carry(S1::c3(), {0, 0, S1::kRes, S1::kRes}); });
}

// C2: the hybrid's image with the sphere equals next-event estimation without it. That holds
// only if W_l and W_p sum to 1 where the sphere blocks the light.
int c2(Args args) {
    S1 const s = S1::c2();
    std::vector<stats::Region> regions = stats::grid(S1::kRes, 8);
    regions.push_back(shadow_region(s));
    return run_checks("c2", args, c2_estimators,
                      {{"C2: the hybrid with the sphere against path tracing without",
                        {{0, 1}},
                        {2},
                        {{regions.size() - 1, "the shadow"}}}},
                      regions, [&](Sizes) { return sides_carry(s, regions.back()); });
}

} // namespace cskref
