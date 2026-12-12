// Records and functors over Spectrum<N> (records.h): four samples act alone; three give a Vec3f's
// bits with the same numbers, and four give them in their first three where the fourth weighs
// nothing; a beam map keeps SpectralBeam's wavelengths, and SpectralPhoton's pick by the host's
// weight.
#include <causticskit/causticskit.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "spectral.h"
#include "support.h"

CSK_NAMESPACE_USE
using namespace csk;

namespace {

template <class R> SpectralOutputs lookups(SpectralInputs const& in) {
    Device const d(DeviceDesc::defaults());
    PhotonMap const m = spectral_map<R>(d, in);
    return host_lookups(m.view<R>(), in);
}

} // namespace

// Each operator acts on each of four samples alone, and a luminance weighs all four.
TEST(Spectral, FourSamplesAreElementWise) {
    Spectrum<4> const a{1.5f, -2.0f, 0.25f, 3.0f}, b{0.5f, 4.0f, -8.0f, 0.75f};
    float const s = 1.25f;
    Spectrum<4> const add = a + b, sub = a - b, mul = a * b, left = s * a, right = a * s,
                      div = a / s, neg = -a, fill(s);
    for (int i = 0; i < 4; ++i) {
        EXPECT_EQ(add[i], a[i] + b[i]) << i;
        EXPECT_EQ(sub[i], a[i] - b[i]) << i;
        EXPECT_EQ(mul[i], a[i] * b[i]) << i;
        EXPECT_EQ(left[i], s * a[i]) << i;
        EXPECT_EQ(right[i], a[i] * s) << i;
        EXPECT_EQ(div[i], a[i] / s) << i;
        EXPECT_EQ(neg[i], -a[i]) << i;
        EXPECT_EQ(fill[i], s) << i;
    }
    BasicLuminance<Spectrum<4>> const lum{{0.1f, 0.2f, 0.3f, 0.4f}};
    EXPECT_EQ(lum(b), 0.1f * b[0] + 0.2f * b[1] + 0.3f * b[2] + 0.4f * b[3]);
}

// A gather's sum of flux x weight, a pick under FluxLuminance and the guide credits it sees, one
// under RecordLuminance, and gather_ray's sum through HgMedium.
TEST(Spectral, SamplesGiveRgbsBits) {
    SpectralInputs const in(2000, 1000);
    SpectralOutputs const rgb = lookups<RgbPhoton>(in);
    EXPECT_TRUE(lookups<SpectralPassPhoton<3>>(in) == rgb);
    EXPECT_TRUE(lookups<SpectralPassPhoton<4>>(in) == rgb);
    auto const some = [](std::vector<uint32_t> const& v) {
        return std::count_if(v.begin(), v.end(), [](uint32_t b) { return b != 0; });
    };
    EXPECT_GT(some(rgb.gathered), 1000);
    EXPECT_GT(some(rgb.along), 1000);
    EXPECT_GT(std::count_if(rgb.credits.begin(), rgb.credits.end(), [](uint64_t c) { return c; }),
              500);
    int picked = 0;
    for (std::size_t i = 0; i < rgb.picked.size(); i += 4) // FluxLuminance's index
        picked += rgb.picked[i] != kNone;
    EXPECT_GT(picked, 500);
}

#if CSK_ENABLE_BEAMS
// HgMedium's term for each beam a window meets, through BeamMap's gather (cskBeamMapGather).
TEST(Spectral, BeamsGiveRgbsBits) {
    csktest::Rng rng{11};
    std::vector<beam::Header> headers(500);
    std::vector<beam::Query> queries(headers.size());
    std::vector<Vec3f> flux, sigma_t;
    std::vector<float> rest;
    for (std::size_t i = 0; i < headers.size(); ++i) {
        csktest::beam_case(rng, i % 4 != 0, headers[i], queries[i]);
        flux.push_back(rng.box(0.0f, 1.0f));
        sigma_t.push_back(rng.box(0.1f, 2.0f));
        rest.push_back(rng.u());
    }
    auto const terms = [&](auto record) {
        using R = decltype(record);
        using S = decltype(R::flux);
        Device const d{DeviceDesc()};
        BeamDeposits<R> pass(d);
        {
            auto b = pass.block(0);
            for (std::size_t i = 0; i < headers.size(); ++i)
                b.push(headers[i], R{spectral_channels<S>(flux[i], rest[i]),
                                     spectral_channels<S>(sigma_t[i], rest[i])});
        }
        BeamMap m(d);
        EXPECT_TRUE(m.build(pass));
        BeamMapView<R> const v = m.view<R>();
        BasicHgMedium<S> medium = spectral_medium<S>();
        medium.sigma_cull = 0.25f;
        std::vector<uint32_t> bits;
        for (beam::Query const& q : queries) {
            std::vector<std::pair<uint32_t, S>> hits;
            EXPECT_TRUE(m.gather(q, [&](uint32_t i, beam::Hit const& h, float kt) {
                hits.push_back({i, medium(v[i], h, q) * kt});
            }));
            std::sort(hits.begin(), hits.end(),
                      [](auto const& a, auto const& b) { return a.first < b.first; });
            for (auto const& [i, c] : hits) {
                bits.push_back(i);
                for (int k = 0; k < 3; ++k) {
                    float const x = c[k];
                    bits.push_back(0);
                    std::memcpy(&bits.back(), &x, sizeof x);
                }
            }
        }
        return bits;
    };
    std::vector<uint32_t> const rgb = terms(RgbBeam{});
    EXPECT_GT(rgb.size(), 4u * 400);
    EXPECT_EQ(terms(SpectralPassBeam<3>{}), rgb);
    EXPECT_EQ(terms(SpectralPassBeam<4>{}), rgb);
}
#endif

#if CSK_ENABLE_BEAMS
// A beam map of SpectralBeam<4> records, its own wavelengths among them, holds each as pushed.
TEST(Spectral, OwnWavelengthBeamsAreKept) {
    csktest::Rng rng{5};
    Device const d{DeviceDesc()};
    std::vector<SpectralBeam<4>> in(200);
    BeamDeposits<SpectralBeam<4>> pass(d);
    {
        auto b = pass.block(0);
        for (uint32_t i = 0; i < in.size(); ++i) {
            for (int c = 0; c < 4; ++c) {
                in[i].flux[c] = rng.u();
                in[i].sigma_t[c] = rng.u();
                in[i].lambda[c] = rng.in(380.0f, 780.0f);
            }
            in[i].guide = i;
            beam::Header h;
            beam::Query q;
            csktest::beam_case(rng, true, h, q);
            b.push(h, in[i]);
        }
    }
    BeamMap m(d);
    ASSERT_TRUE(m.build(pass));
    BeamMapView<SpectralBeam<4>> const v = m.view<SpectralBeam<4>>();
    ASSERT_EQ(v.n, in.size());
    std::vector<bool> seen(in.size());
    for (uint32_t j = 0; j < v.n; ++j) {
        uint32_t const i = v[j].guide;
        ASSERT_TRUE(i < in.size() && !seen[i]) << j;
        seen[i] = true;
        EXPECT_EQ(std::memcmp(&v[j], &in[i], sizeof(SpectralBeam<4>)), 0) << j;
    }
    EXPECT_EQ(m.view<RgbBeam>().n, 0u); // another record
}
#endif

// Weighed by the host's luminance at each photon's own wavelengths, a pick takes a photon the
// gather visits, and its scale x weight is the gather's sum of weight x luminance.
TEST(Spectral, OwnWavelengthsPickByTheHostsWeight) {
    SpectralInputs const in(2000, 1000);
    Device const d(DeviceDesc::defaults());
    std::mt19937 rng(3);
    std::uniform_real_distribution<float> nm(380.0f, 780.0f);
    PhotonDeposits<SpectralPhoton<4>> pass(d);
    {
        auto b = pass.block(0);
        for (uint32_t i = 0; i < in.deposits.size(); ++i) {
            SpectralPhoton<4> r{in.dirs[i], spectral_channels<Spectrum<4>>(in.flux[i], in.rest[i])};
            for (float& l : r.lambda)
                l = nm(rng);
            b.push(in.deposits[i], r);
        }
    }
    PhotonMap m(d);
    ASSERT_TRUE(m.build(pass, Radius::knn(16, 0.2f)));
    PhotonMapView<SpectralPhoton<4>> const v = m.view<SpectralPhoton<4>>();
    ASSERT_EQ(v.n, in.deposits.size());
    auto const y = [&](uint32_t i) { // a Gaussian about 555 nm in place of CIE's
        float s = 0.0f;
        for (int c = 0; c < 4; ++c) {
            float const t = (v[i].lambda[c] - 555.0f) / 80.0f;
            s += v[i].flux[c] * std::exp(-t * t);
        }
        return s;
    };
    int picked = 0;
    for (Query const& q : in.queries) {
        double sum = 0.0;
        std::vector<uint32_t> seen;
        gather(v, q, Kernel::Uniform, [&](uint32_t i, float w) {
            sum += static_cast<double>(w) * static_cast<double>(y(i));
            seen.push_back(i);
        });
        Picked const p = pick(v, q, Kernel::Uniform, y);
        ASSERT_EQ(bool(p), sum > 0.0);
        if (!p)
            continue;
        ++picked;
        EXPECT_NE(std::find(seen.begin(), seen.end(), p.index), seen.end());
        EXPECT_NEAR(static_cast<double>(p.scale) * static_cast<double>(y(p.index)), sum,
                    1e-5 * sum);
    }
    EXPECT_GT(picked, 500);
}
