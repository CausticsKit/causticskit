// The lookups that test_spectral.cpp and test_gpu_maps.cpp run over records of any channel type,
// on the host and in a plain CUDA kernel (gpu_spectral.cu), and their inputs.
#pragma once

#include <causticskit/guide.h>
#include <causticskit/records.h>
#if !defined(__CUDACC__)
// For spectral_map. gpu_spectral.cu builds no map, and its GpuDeviceDesc would lack OptiX's table.
#include <causticskit/causticskit.hpp>

#include <gtest/gtest.h>
#endif

#include <cstdint>
#include <cstring>
#include <random>
#include <utility>
#include <vector>

CSK_NAMESPACE_USE

// For query i: the gather's sum of flux x weight, a pick under FluxLuminance that credits the
// guide with what it sees, and a pick under RecordLuminance. For ray i: gather_ray's sum of
// medium term x weight.
template <class R> struct SpectralLookups {
    using S = decltype(R::flux);
    csk::PhotonMapView<R> map;
    csk::BasicLuminance<S> lum;
    csk::BasicHgMedium<S> medium;
    csk::guide::FeedbackView feedback;
    csk::Query const* queries;
    csk::RayQuery const* rays;
    S* gathered;
    csk::Picked* picked; // two per query
    S* along;

    CSK_HD void operator()(uint32_t i) const {
        csk::Query const q = queries[i];
        S g{};
        csk::gather(map, q, csk::Kernel::Cone,
                    [&](uint32_t j, float w) { g = g + map[j].flux * w; });
        gathered[i] = g;
        auto const credit = [&](uint32_t j, float w) {
            csk::guide::credit(feedback, csk::guide::Channel::Surface, map[j].guide, w);
        };
        picked[2 * i] = csk::pick(map, q, csk::Kernel::Uniform, csk::FluxLuminance<R>{map, lum},
                                  csk::AcceptAll{}, credit);
        csk::RecordLuminance<R> const weight{lum};
        picked[2 * i + 1] =
            csk::pick(map, q, csk::Kernel::Cone, [&](uint32_t j) { return weight(map[j]); });
        S a{};
        csk::gather_ray(map, rays[i], csk::Kernel::Biweight, [&](uint32_t j, float t, float w) {
            a = a + medium(map[j], t, rays[i]) * w;
        });
        along[i] = a;
    }
};

// Queues l(i) for i < n, one per thread, on `stream` (a cudaStream_t). Defined for RgbPhoton,
// SpectralPassPhoton<3> and SpectralPassPhoton<4> (gpu_spectral.cu).
template <class R> void queue_lookups(SpectralLookups<R> const& l, uint32_t n, void* stream);

// Channels of any type: the first three from rgb, any others set to `rest`.
template <class S> S spectral_channels(csk::Vec3f rgb, float rest) {
    S s(rest);
    for (int c = 0; c < 3; ++c)
        s[c] = rgb[c];
    return s;
}

// Rec. 709 luminance; channels past the third weigh nothing.
template <class S> csk::BasicLuminance<S> spectral_luminance() {
    return {spectral_channels<S>({0.2126f, 0.7152f, 0.0722f}, 0.0f)};
}
// A chromatic medium whose coefficients past the third differ from the RGB ones.
template <class S> csk::BasicHgMedium<S> spectral_medium() {
    return {spectral_channels<S>({0.5f, 0.25f, 0.125f}, 0.3f),
            spectral_channels<S>({1.0f, 2.0f, 4.0f}, 0.7f), 0.6f};
}

// n timed deposits in the unit cube, whose records use their own index as the guide cell, and
// nq queries and camera rays through the cube.
struct SpectralInputs {
    std::vector<csk::Deposit> deposits;
    std::vector<csk::PhotonTime> times;
    std::vector<csk::Vec3f> dirs, flux;
    std::vector<float> rest;
    std::vector<csk::Query> queries;
    std::vector<csk::RayQuery> rays;

    SpectralInputs(uint32_t n, uint32_t nq) {
        std::mt19937 rng(n);
        std::uniform_real_distribution<float> u01(0.0f, 1.0f);
        auto const u = [&] { return u01(rng); };
        auto const box = [&] { return csk::Vec3f{u(), u(), u()}; };
        auto const unit = [&] {
            csk::Vec3f const v = box() - csk::Vec3f(0.5f);
            return v / csk::length(v);
        };
        for (uint32_t i = 0; i < n; ++i) {
            deposits.push_back({box(), 0.0f});
            times.push_back({u(), i % 3 ? 0.05f + 0.4f * u() : 1.0f});
            dirs.push_back(unit());
            flux.push_back(box());
            rest.push_back(u());
        }
        for (uint32_t i = 0; i < nq; ++i) {
            csk::Query q;
            q.x = i % 2 ? box() : deposits[i % n].pos + (box() - csk::Vec3f(0.5f)) * 0.1f;
            q.u = u();
            q.r = i % 4 < 2 ? 0.0f : 0.02f + 0.1f * u();
            q.time = i % 3 ? u() : -1.0f;
            queries.push_back(q);
            csk::RayQuery r;
            r.d = unit();
            r.o = q.x - r.d * (0.5f * u());
            r.t0 = 0.2f * u();
            r.t1 = r.t0 + 0.5f + u();
            r.r0 = i % 4 == 3 ? 0.0f : 0.01f + 0.05f * u();
            r.dr = i % 4 == 1 ? 0.02f * u() : 0.0f;
            r.time = q.time;
            rays.push_back(r);
        }
    }

    // Deposit i's record. Its wavelengths, if R has them, stay 0.
    template <class R> R record(uint32_t i) const {
        R r{};
        r.dir = dirs[i];
        r.flux = spectral_channels<decltype(R::flux)>(flux[i], rest[i]);
        r.guide = i;
        return r;
    }
};

// A run's outputs, channels 0-2 of each sum as bits, so that runs over any channel type compare.
struct SpectralOutputs {
    std::vector<uint32_t> gathered, picked, along;
    std::vector<uint64_t> credits;

    template <class S>
    SpectralOutputs(std::vector<S> const& g, std::vector<csk::Picked> const& p,
                    std::vector<S> const& a, std::vector<uint64_t> c)
        : credits(std::move(c)) {
        auto const add = [](std::vector<uint32_t>& to, float x) {
            uint32_t b;
            std::memcpy(&b, &x, sizeof b);
            to.push_back(b);
        };
        for (std::size_t i = 0; i < g.size(); ++i)
            for (int k = 0; k < 3; ++k) {
                add(gathered, g[i][k]);
                add(along, a[i][k]);
            }
        for (csk::Picked const& x : p) {
            picked.push_back(x.index);
            add(picked, x.scale);
        }
    }
    bool operator==(SpectralOutputs const& o) const {
        return gathered == o.gathered && picked == o.picked && along == o.along &&
               credits == o.credits;
    }
};

// The lookups of in's queries and rays over v, a map of its records, on the host.
template <class R>
SpectralOutputs host_lookups(csk::PhotonMapView<R> const& v, SpectralInputs const& in) {
    using S = decltype(R::flux);
    std::size_t const nq = in.queries.size();
    std::vector<S> g(nq), a(nq);
    std::vector<csk::Picked> p(2 * nq);
    std::vector<uint64_t> c(in.deposits.size());
    SpectralLookups<R> const l{v,
                               spectral_luminance<S>(),
                               spectral_medium<S>(),
                               {c.data(), nullptr, static_cast<uint32_t>(c.size())},
                               in.queries.data(),
                               in.rays.data(),
                               g.data(),
                               p.data(),
                               a.data()};
    for (uint32_t i = 0; i < nq; ++i)
        l(i);
    return {g, p, a, std::move(c)};
}

#if !defined(__CUDACC__)
// The map of in's deposits with records R under Knn radii.
template <class R> csk::PhotonMap spectral_map(csk::Device const& d, SpectralInputs const& in) {
    csk::DepositsDesc desc;
    desc.timed = true;
    csk::PhotonDeposits<R> pass(d, desc);
    {
        auto b = pass.block(0);
        for (uint32_t i = 0; i < in.deposits.size(); ++i)
            b.push(in.deposits[i], in.record<R>(i), in.times[i]);
    }
    csk::PhotonMap m(d);
    EXPECT_TRUE(m.build(pass, csk::Radius::knn(16, 0.2f)));
    return m;
}
#endif
