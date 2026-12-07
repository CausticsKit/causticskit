// S1's Phong lobe, its samples against its pdf (plan-m4 8 "GM5"; PLAN.md 9's Mitsuba-style
// chi^2), its photons' light_pdf, and its sphere's shadow.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "s1.h"
#include "tests/support.h"

using namespace cskref;

// Directions binned by (cos theta, phi) about the normal, against the pdf integrated over
// each bin by the midpoint rule; wo at 0, 45 and 80 degrees, the last with part of the
// lobe below the surface.
TEST(S1, PhongSamplesFollowItsPdf) {
    Phong const phong{0.9f, 30.0f};
    Vec3f const n{0.0f, 0.0f, 1.0f};
    constexpr int nt = 64, np = 128, sub = 8, samples = 1 << 20;
    auto const cell = [](int t, int p) { return static_cast<std::size_t>(t * np + p); };
    double const two_pi = 2.0 * csk::pi<double>;
    for (int deg : {0, 45, 80}) {
        float const a = static_cast<float>(deg) * csk::pi<float> / 180.0f;
        Vec3f const wo{std::sin(a), 0.0f, std::cos(a)};
        std::vector<double> obs(nt * np), expected(nt * np);
        for (uint32_t i = 0; i < samples; ++i) {
            Rng rng(1, static_cast<uint32_t>(deg), i);
            Vec3f const wi = phong.sample(wo, n, {rng.uniform(), rng.uniform()});
            double const phi = std::atan2(static_cast<double>(wi.y), static_cast<double>(wi.x));
            int const t = std::min(nt - 1, static_cast<int>((wi.z + 1.0f) / 2.0f * nt));
            int const p =
                std::min(np - 1, static_cast<int>((phi < 0 ? phi + two_pi : phi) / two_pi * np));
            obs[cell(t, p)] += 1.0;
        }
        for (int t = 0; t < nt; ++t)
            for (int p = 0; p < np; ++p)
                for (int i = 0; i < sub; ++i)
                    for (int j = 0; j < sub; ++j) {
                        double const z = -1.0 + 2.0 * (t + (i + 0.5) / sub) / nt;
                        double const phi = two_pi * (p + (j + 0.5) / sub) / np;
                        double const r = std::sqrt(1.0 - z * z);
                        Vec3f const wi{static_cast<float>(r * std::cos(phi)),
                                       static_cast<float>(r * std::sin(phi)),
                                       static_cast<float>(z)};
                        expected[cell(t, p)] += static_cast<double>(phong.pdf(wo, wi, n)) *
                                                (2.0 / nt) * (two_pi / np) / (sub * sub) * samples;
                    }
        EXPECT_TRUE(csktest::chi2_test(obs, expected)) << "wo at " << deg << " degrees";
    }
}

// At normal incidence f cos integrates to ks, "the fraction of the perpendicularly incoming
// energy that is reflected specularly" (Lawrence p. 1): the midpoint rule over cos theta, f
// being symmetric about the normal there.
TEST(S1, PhongReflectsKsAtNormalIncidence) {
    Vec3f const n{0.0f, 0.0f, 1.0f};
    constexpr int m = 8192;
    for (float e : {1.0f, 30.0f, 50.0f}) {
        Phong const phong{0.9f, e};
        double albedo = 0.0;
        for (int i = 0; i < m; ++i) {
            double const c = (i + 0.5) / m;
            Vec3f const wi{static_cast<float>(std::sqrt(1.0 - c * c)), 0.0f, static_cast<float>(c)};
            albedo += static_cast<double>(phong.f(n, wi, n)) * c * 2.0 * csk::pi<double> / m;
        }
        EXPECT_NEAR(albedo, 0.9, 1e-5) << "n " << e;
    }
}

// A photon's light_pdf is the pl a camera path computes at its last vertex, the photon's first
// caster (CK20 7.1, eqs. 8-9), found from the deposit back along its dir: on a Phong caster,
// and on the sphere, a delta vertex, where it is the light's pdf alone.
TEST(S1, PhotonLightPdfIsTheCamerasPl) {
    struct Deposits {
        std::vector<std::pair<Vec3f, csk::RgbPhoton>> v;
        void push(csk::Deposit const& d, csk::RgbPhoton const& r, csk::PhotonTime = {}) {
            v.push_back({d.pos, r});
        }
    };
    for (S1 const& s : {S1::caustic(), S1::shadow(), S1::c3(), S1::c2()}) {
        Quad const light = s.light_at(0.0f);
        int checked = 0;
        for (uint32_t i = 0; i < 4096 && checked < 64; ++i) {
            Rng rng(2, 0, i);
            Vec3f const y = light.point({rng.uniform(), rng.uniform()});
            Vec3f const d = sample_cosine(light.normal(), {rng.uniform(), rng.uniform()});
            Deposits out;
            walk_photon(s, y, d, Vec3f(1.0f), 0.0f, rng, out);
            if (out.v.empty())
                continue;
            auto const& [x, photon] = out.v[0];
            S1::Hit const h = s.intersect(x, photon.dir, S1::Part::Floor, 0.0f);
            ASSERT_TRUE(h.part == (s.has_caster ? S1::Part::Caster : S1::Part::Sphere));
            Vec3f const p = x + photon.dir * (s.has_caster ? h.t : h.exit);
            float pl = light.pdf(p, y);
            if (s.has_caster)
                pl = csk::mis::pl(pl, s.phong.pdf(-photon.dir, normalize(y - p), s.caster.normal()),
                                  false);
            EXPECT_NEAR(photon.light_pdf, pl, 1e-4f * pl);
            ++checked;
        }
        EXPECT_EQ(checked, 64);
    }
}

// Seen from the light's centre, the sphere hides the floor just inside shadow_radius() and not
// just outside it.
TEST(S1, SphereShadowRadius) {
    for (S1 const& s : {S1::shadow(), S1::c2()}) {
        for (int k = 0; k < 8; ++k) {
            float const phi = csk::pi<float> * static_cast<float>(k) / 4.0f;
            for (float f : {0.999f, 1.001f}) {
                float const r = f * s.shadow_radius();
                Vec3f const x{s.centre.x + r * std::cos(phi), s.centre.y + r * std::sin(phi), 0.0f};
                S1::Hit const h =
                    s.intersect(s.light.c, normalize(x - s.light.c), S1::Part::Light, 0.0f);
                EXPECT_TRUE(h.part == (f < 1.0f ? S1::Part::Sphere : S1::Part::Floor))
                    << "at " << f << " of the radius, " << k << " eighths of a turn";
            }
        }
    }
}
