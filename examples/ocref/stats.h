// ocref's statistical judgment (plan-m4 7): an estimator's seeds reduced to region sums, two
// estimators compared region by region by Welch's t, or by a paired t where they share
// photons, and a check failed by Bonferroni over its regions.
#pragma once

#include <opencaustics/math.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

OC_NAMESPACE_USE

namespace ocref::stats {

// Pixels [x0, x1) x [y0, y1) of a res x res image, its rows bottom to top.
struct Region {
    int x0, y0, x1, y1;
};

// Channel c's sum over a region.
inline double sum(std::vector<oc::Vec3f> const& img, int res, Region r, int c) {
    double s = 0.0;
    for (int y = r.y0; y < r.y1; ++y)
        for (int x = r.x0; x < r.x1; ++x)
            s += static_cast<double>(img[static_cast<std::size_t>(y * res + x)][c]);
    return s;
}

// A sample's mean and unbiased variance, of n >= 2 values.
struct Moments {
    double mean, var, n;
};

inline Moments moments(std::vector<double> const& x) {
    Moments m{0.0, 0.0, static_cast<double>(x.size())};
    for (double v : x)
        m.mean += v;
    m.mean /= m.n;
    for (double v : x)
        m.var += (v - m.mean) * (v - m.mean);
    m.var /= m.n - 1.0;
    return m;
}

// A t statistic and its degrees of freedom.
struct T {
    double t, nu;
};

// Welch's t with Welch-Satterthwaite degrees of freedom (NIST/SEMATECH e-Handbook 1.3.5.3).
inline T welch(Moments a, Moments b) {
    double const va = a.var / a.n, vb = b.var / b.n;
    return {(a.mean - b.mean) / std::sqrt(va + vb),
            (va + vb) * (va + vb) / (va * va / (a.n - 1.0) + vb * vb / (b.n - 1.0))};
}

// The paired t of a_s - b_s, with S - 1 degrees of freedom (NIST/SEMATECH e-Handbook 7.3.1.1).
inline T paired(std::vector<double> const& a, std::vector<double> const& b) {
    assert(a.size() == b.size());
    std::vector<double> d(a.size());
    for (std::size_t s = 0; s < d.size(); ++s)
        d[s] = a[s] - b[s];
    Moments const m = moments(d);
    return {m.mean / std::sqrt(m.var / m.n), m.n - 1.0};
}

// I_x(a, b), the regularized incomplete beta, by its continued fraction (DLMF 8.17.22-23),
// summed by the forward series algorithm (DLMF 3.10.13-15, a_0 = 1 and a_k = -d_k). It
// converges rapidly for x < (a + 1) / (a + b + 2); NaN if it has not after 1000 terms.
inline double beta_inc(double x, double a, double b) {
    double c = 1.0, t = 1.0, rho = 0.0;
    for (int k = 1; k <= 1000; ++k) {
        double const m = k / 2; // d_k is d_2m or d_2m+1
        double const d = k % 2 ? -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))
                               : m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m));
        rho = -d * (1.0 + rho) / (1.0 + d * (1.0 + rho));
        t *= rho;
        c += t;
        if (std::abs(t) <= 1e-15 * std::abs(c))
            return std::exp(a * std::log(x) + b * std::log1p(-x) - std::log(a) - std::lgamma(a) -
                            std::lgamma(b) + std::lgamma(a + b)) *
                   c;
    }
    return std::numeric_limits<double>::quiet_NaN();
}

// Student's t's two-sided p, I_x(nu / 2, 1 / 2) with x = nu / (nu + t^2) (A&S 26.7.1), or
// 1 - I_{1 - x}(1 / 2, nu / 2) where x is past the fraction's range (DLMF 8.17.4).
inline double p_value(T s) {
    double const a = s.nu / 2.0, b = 0.5, t2 = s.t * s.t, x = s.nu / (s.nu + t2);
    return x < (a + 1.0) / (a + b + 2.0) ? beta_inc(x, a, b)
                                         : 1.0 - beta_inc(t2 / (s.nu + t2), b, a);
}

// Bonferroni at family level alpha over a check's K regions: every p >= alpha / K. A check
// without regions fails, as does a NaN p, which t = 0 / 0 gives where neither sample varies
// (paired: where the differences do not): a check's regions must carry signal.
inline bool bonferroni(std::vector<double> const& p, double alpha = 0.01) {
    double const level = alpha / static_cast<double>(p.size());
    return !p.empty() && std::all_of(p.begin(), p.end(), [&](double q) { return q >= level; });
}

} // namespace ocref::stats
