// Mitsuba's chi-square test (mitsuba 0.5, src/libcore/chisquare.cpp): cells expected
// fewer than 5 times are pooled, an observation where none is expected fails, and the
// statistic's p-value must be at least 1%, Sidak-corrected for `tests` tests (its runTest).
// The p-value is Wilson & Hilferty's (1931) normal approximation, close at these degrees of
// freedom. Counts of uniform K-subsets of N cells, rather than of single draws, have the
// multinomial's covariance times fpc = (N - K) / (N - 1) (the multivariate hypergeometric's),
// so every design effect is fpc, and Rao & Scott's (1981, JASA 76) first-order correction,
// the statistic over fpc, is exact.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <vector>

#include <gtest/gtest.h>

inline ::testing::AssertionResult chi2_test(std::vector<double> const& obs,
                                            std::vector<double> const& expected, int tests = 1,
                                            double fpc = 1.0) {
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
    --dof; // the counts' total is fixed
    if (dof < 1)
        return ::testing::AssertionFailure() << "no degrees of freedom";
    double const k = dof, v = 2.0 / (9.0 * k);
    double const p = 0.5 * std::erfc((std::cbrt(chi2 / k) - (1.0 - v)) / std::sqrt(2.0 * v));
    double const alpha = 1.0 - std::pow(1.0 - 0.01, 1.0 / tests);
    if (p >= alpha)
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
