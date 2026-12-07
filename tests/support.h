// What the CPU and GPU tests share: random inputs, bitwise equality, chi-square and mean tests.
#pragma once

#include <causticskit/beam.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

#include <gtest/gtest.h>

namespace csktest {

constexpr float kInf = std::numeric_limits<float>::infinity();
constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

inline bool same(float a, float b) {
    return std::memcmp(&a, &b, sizeof a) == 0;
}
inline bool same(csk::Vec3f a, csk::Vec3f b) {
    return same(a.x, b.x) && same(a.y, b.y) && same(a.z, b.z);
}

// The same stream on every platform: an LCG's top bits.
struct Rng {
    uint64_t s;
    uint32_t next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<uint32_t>(s >> 32);
    }
    float u() { return static_cast<float>(next() >> 8) * 0x1p-24f; } // [0, 1)
    float in(float a, float b) { return a + (b - a) * u(); }
    float log_in(float e0, float e1) { return std::exp2(in(e0, e1)); }
    csk::Vec3f box(float a, float b) { return {in(a, b), in(a, b), in(a, b)}; }
    csk::Vec3f unit() {
        float const z = in(-1.0f, 1.0f), phi = in(0.0f, csk::two_pi<float>);
        float const r = std::sqrt(std::max(0.0f, 1.0f - z * z));
        return {r * std::cos(phi), r * std::sin(phi), z};
    }
};

// A random beam and a window of a camera ray, which is aimed near the beam when `aimed`.
inline void beam_case(Rng& rng, bool aimed, csk::beam::Header& b, csk::beam::Query& q) {
    b = {rng.box(-1.0f, 1.0f), rng.box(-1.0f, 1.0f), rng.in(0.01f, 0.3f)};
    q.dir = rng.unit();
    csk::Vec3f const at = b.p0 + (b.p1 - b.p0) * rng.u() + rng.box(-0.3f, 0.3f);
    q.origin = aimed ? at - q.dir * rng.in(0.0f, 3.0f) : rng.box(-2.0f, 2.0f);
    q.t_near = rng.in(0.0f, 1.0f);
    q.t_far = q.t_near + rng.in(0.0f, 4.0f);
    q.u_width = rng.u();
    q.w_pixel = rng.next() % 3 ? rng.in(0.0f, 0.2f) : 0.0f;
}

// Mitsuba's chi-square test (mitsuba 0.5, src/libcore/chisquare.cpp): cells expected
// fewer than 5 times are pooled, an observation where none is expected fails, and the
// statistic's p-value must be at least 1%, Sidak-corrected for `tests` tests (its runTest).
// The p-value is Wilson & Hilferty's (1931) normal approximation, close at these degrees of
// freedom. `totals`: the distributions the cells hold, each of a fixed total. Counts of
// uniform K-subsets of N cells, rather than of single draws, have the multinomial's covariance
// times fpc = (N - K) / (N - 1) (the multivariate hypergeometric's), so every design effect is
// fpc, and Rao & Scott's (1981, JASA 76) first-order correction, the statistic over fpc, is
// exact.
inline ::testing::AssertionResult chi2_test(std::vector<double> const& obs,
                                            std::vector<double> const& expected, int totals = 1,
                                            int tests = 1, double fpc = 1.0) {
    std::vector<size_t> order(obs.size());
    std::iota(order.begin(), order.end(), size_t{0});
    std::sort(order.begin(), order.end(),
              [&](size_t a, size_t b) { return expected[a] < expected[b]; });
    double chi2 = 0.0, pooled_obs = 0.0, pooled_exp = 0.0;
    int dof = 0;
    for (size_t i : order) {
        if (expected[i] == 0.0 && obs[i] > 0.0)
            return ::testing::AssertionFailure()
                   << obs[i] << " observations in cell " << i << ", where none is expected";
        if (expected[i] < 5.0 || (pooled_obs + pooled_exp > 0.0 && pooled_exp < 5.0)) {
            pooled_obs += obs[i];
            pooled_exp += expected[i];
        } else {
            chi2 += (obs[i] - expected[i]) * (obs[i] - expected[i]) / expected[i];
            ++dof;
        }
    }
    if (pooled_exp > 0.0) {
        chi2 += (pooled_obs - pooled_exp) * (pooled_obs - pooled_exp) / pooled_exp;
        ++dof;
    }
    chi2 /= fpc;
    dof -= totals;
    if (dof < 1)
        return ::testing::AssertionFailure() << "no degrees of freedom";
    double const k = dof, v = 2.0 / (9.0 * k);
    double const p = 0.5 * std::erfc((std::cbrt(chi2 / k) - (1.0 - v)) / std::sqrt(2.0 * v));
    if (p >= 1.0 - std::pow(1.0 - 0.01, 1.0 / tests))
        return ::testing::AssertionSuccess();
    return ::testing::AssertionFailure() << "chi2 " << chi2 << ", " << dof << " dof, p " << p;
}

// The mean of `count` samples is within z standard errors of `truth`.
inline ::testing::AssertionResult mean_test(double sum, double sum2, double count, double truth,
                                            double z) {
    double const mean = sum / count;
    double const se = std::sqrt((sum2 / count - mean * mean) / (count - 1.0));
    if (std::abs(mean - truth) <= z * se)
        return ::testing::AssertionSuccess();
    return ::testing::AssertionFailure()
           << "mean " << mean << ", truth " << truth << ", " << (mean - truth) / se << " se";
}

} // namespace csktest
