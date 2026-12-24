// The statistics of cskref's checks: region sums per seed, Welch's and paired t tests per
// region, Bonferroni over the regions, an A/A calibration by Kolmogorov's test, and the RMSE
// slope of a progressive estimate.
#pragma once

#include <causticskit/math.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <vector>

CSK_NAMESPACE_USE

namespace cskref::stats {

// An estimator returns its image for a seed, or an empty image if it failed.
using Image = std::vector<csk::Vec3f>;
struct Estimator {
    char const* name;
    std::function<Image(uint32_t seed)> image;
};

// Pixels [x0, x1) x [y0, y1) of a res x res image. Rows run bottom to top.
struct Region {
    int x0, y0, x1, y1;
};

inline double sum(Image const& img, int res, Region r, int c) {
    double s = 0.0;
    for (int y = r.y0; y < r.y1; ++y)
        for (int x = r.x0; x < r.x1; ++x)
            s += static_cast<double>(img[static_cast<std::size_t>(y * res + x)][c]);
    return s;
}

// The edge of a res x res image over its peak: the largest mean of w consecutive border pixels
// over the largest pixel. w divides res. The mean keeps one rare path from deciding the result.
inline double edge_peak(Image const& img, int res, int w, int c = 0) {
    auto const at = [&](int x, int y) {
        return static_cast<double>(img[static_cast<std::size_t>(y * res + x)][c]);
    };
    double peak = 0.0, edge = 0.0;
    for (csk::Vec3f const& v : img)
        peak = std::max(peak, static_cast<double>(v[c]));
    for (int i = 0; i < res; i += w) {
        double s[4] = {}; // bottom, top, left, right
        for (int j = i; j < i + w; ++j) {
            s[0] += at(j, 0);
            s[1] += at(j, res - 1);
            s[2] += at(0, j);
            s[3] += at(res - 1, j);
        }
        for (double v : s)
            edge = std::max(edge, v / w);
    }
    return edge / peak;
}

// The whole image, then a bins x bins grid of equal regions. bins divides res.
inline std::vector<Region> grid(int res, int bins) {
    std::vector<Region> r{{0, 0, res, res}};
    int const w = res / bins;
    for (int j = 0; j < bins; ++j)
        for (int i = 0; i < bins; ++i)
            r.push_back({i * w, j * w, (i + 1) * w, (j + 1) * w});
    return r;
}

// sums[k][s] is the channel-c sum of region k in image(first + s), for s < seeds. An empty
// (failed) image gives NaN.
using Sums = std::vector<std::vector<double>>;
template <class F>
Sums sums(F&& image, int res, std::vector<Region> const& regions, uint32_t first, uint32_t seeds,
          int c = 0) {
    Sums r(regions.size(), std::vector<double>(seeds));
    for (uint32_t s = 0; s < seeds; ++s) {
        Image const img = image(first + s);
        for (std::size_t k = 0; k < regions.size(); ++k)
            r[k][s] = img.empty() ? std::numeric_limits<double>::quiet_NaN()
                                  : sum(img, res, regions[k], c);
    }
    return r;
}

// The mean and unbiased variance of a sample of n >= 2 values.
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

// The moments of a_s - b_s.
inline Moments differences(std::vector<double> const& a, std::vector<double> const& b) {
    assert(a.size() == b.size());
    std::vector<double> d(a.size());
    for (std::size_t s = 0; s < d.size(); ++s)
        d[s] = a[s] - b[s];
    return moments(d);
}

// The paired t of a_s - b_s, with S - 1 degrees of freedom (NIST/SEMATECH e-Handbook 7.3.1.1).
inline T paired(std::vector<double> const& a, std::vector<double> const& b) {
    Moments const m = differences(a, b);
    return {m.mean / std::sqrt(m.var / m.n), m.n - 1.0};
}

// The regularised incomplete beta function I_x(a, b), by its continued fraction (DLMF
// 8.17.22-23) summed with the forward series algorithm (DLMF 3.10.13-15, with a_k = -d_k). It
// converges fast for x < (a + 1) / (a + b + 2). NaN if it has not converged after 1000 terms.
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

// The two-sided p of Student's t: I_x(nu / 2, 1 / 2) with x = nu / (nu + t^2) (A&S 26.7.1), or
// 1 - I_{1 - x}(1 / 2, nu / 2) where the fraction would converge slowly (DLMF 8.17.4).
inline double p_value(T s) {
    double const a = s.nu / 2.0, b = 0.5, t2 = s.t * s.t, x = s.nu / (s.nu + t2);
    return x < (a + 1.0) / (a + b + 2.0) ? beta_inc(x, a, b)
                                         : 1.0 - beta_inc(t2 / (s.nu + t2), b, a);
}

// The regions a check judges: region 0 (the total) and every region that holds at least `share`
// of the two estimators' pooled total, so that its seed sums are near normal. For identically
// distributed normal seeds the pooled mean is independent of the t statistic, so Bonferroni over
// the kept regions holds its level (Bourgon, Gentleman & Huber 2010, PNAS 107(21), "Marginal
// Independence of Filter and Test Statistics"). The share has no source; the A/A calibration
// checks it.
inline std::vector<std::size_t> judged(Sums const& a, Sums const& b, double share = 1e-3) {
    auto const pooled = [&](std::size_t k) { return moments(a[k]).mean + moments(b[k]).mean; };
    std::vector<std::size_t> r{0};
    for (std::size_t k = 1; k < a.size(); ++k)
        if (pooled(k) >= share * pooled(0))
            r.push_back(k);
    return r;
}

// The p of each judged region by Welch's t between two estimators' sums.
inline std::vector<double> welch_p(Sums const& a, Sums const& b) {
    std::vector<double> p;
    for (std::size_t k : judged(a, b))
        p.push_back(p_value(welch(moments(a[k]), moments(b[k]))));
    return p;
}

// The p of each judged region by the paired t, for two estimators whose seeds share samples.
inline std::vector<double> paired_p(Sums const& a, Sums const& b) {
    std::vector<double> p;
    for (std::size_t k : judged(a, b))
        p.push_back(p_value(paired(a[k], b[k])));
    return p;
}

// The ratio of two estimators' means and its 95% half-width, by the normal approximation with
// the mean of b taken as exact. `paired` if their seeds share samples.
struct Ratio {
    double r, ci95;
};
inline Ratio ratio(std::vector<double> const& a, std::vector<double> const& b,
                   bool paired = false) {
    Moments const ma = moments(a), mb = moments(b);
    auto const se2 = [](Moments m) { return m.var / m.n; };
    double const v = paired ? se2(differences(a, b)) : se2(ma) + se2(mb);
    return {ma.mean / mb.mean, 1.96 * std::sqrt(v) / mb.mean};
}

// If n = 2^j, adds to e2[j] the relative squared error of channel 0 of sum / n, the estimate
// after n passes [KZ11 eq. 7], against `exact`, as a mean over the points and the seeds.
inline void checkpoint(double* e2, uint32_t seeds, uint32_t n, std::vector<csk::Vec3f> const& sum,
                       std::vector<double> const& exact) {
    int j = 0;
    while ((1u << j) < n)
        ++j;
    for (std::size_t i = 0; (1u << j) == n && i < exact.size(); ++i) {
        double const e = static_cast<double>(sum[i].x) / n / exact[i] - 1.0;
        e2[j] += e * e / static_cast<double>(exact.size() * seeds);
    }
}

// The log-log slope of a progressive estimate's RMSE, from its mean squared errors after 1, 2,
// 4, ..., 256 passes: a least-squares fit from 4 passes on.
inline double slope(double const* mse) {
    double sx = 0, sy = 0, sxx = 0, sxy = 0, m = 0;
    for (int j = 2; j < 9; ++j) {
        double const x = j * std::log(2.0), y = 0.5 * std::log(mse[j]);
        sx += x, sy += y, sxx += x * x, sxy += x * y, m += 1;
    }
    return (m * sxy - sx * sy) / (m * sxx - sx * sx);
}

// Whether the slope is -1/3 +- 0.05, as expected at alpha = 2/3 [KZ11 eqs. 14, 19]. Prints the
// slope after `what`.
inline bool slope_ok(char const* what, double const* mse) {
    double const s = slope(mse);
    std::printf("%s: slope %.3f, -1/3 +- 0.05 expected\n", what, s);
    return std::abs(s + 1.0 / 3.0) <= 0.05;
}

// The p of Kolmogorov's test of n values against the uniform distribution on [0, 1], by the
// limiting distribution L of sqrt(n) D_n (Marsaglia, Tsang & Wang 2003, JSS 8(18), secs. 1 and
// 3). The error is at most about 0.28 / sqrt(n), so n should be in the hundreds.
inline double ks_p(std::vector<double> x) {
    if (std::any_of(x.begin(), x.end(), [](double v) { return std::isnan(v); }))
        return std::numeric_limits<double>::quiet_NaN();
    std::sort(x.begin(), x.end());
    double const n = static_cast<double>(x.size());
    double d = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i)
        d = std::max(
            {d, (static_cast<double>(i) + 1.0) / n - x[i], x[i] - static_cast<double>(i) / n});
    double const t = std::sqrt(n) * d, pi = csk::pi<double>;
    double s = 0.0; // L(t) t / sqrt(2 pi) for t < 1, else 1 - L(t)
    for (int i = 1; i <= 10; ++i)
        s += t < 1.0 ? std::exp(-(2 * i - 1) * (2 * i - 1) * pi * pi / (8.0 * t * t))
                     : (i % 2 ? 2.0 : -2.0) * std::exp(-2.0 * i * i * t * t);
    return t < 1.0 ? 1.0 - std::sqrt(2.0 * pi) / t * s : s;
}

// P(X >= k) for X ~ Binomial(n, x), k >= 1: I_x(k, n - k + 1) (DLMF 8.17.5), by 8.17.4
// where the fraction would converge slowly.
inline double binomial_tail(uint32_t k, uint32_t n, double x) {
    double const a = k, b = static_cast<double>(n) - a + 1.0;
    return x < (a + 1.0) / (a + b + 2.0) ? beta_inc(x, a, b) : 1.0 - beta_inc(1.0 - x, b, a);
}

// Bonferroni at family level alpha over a check's K regions: passes if every p >= alpha / K.
// A check without regions fails. So does a NaN p, which t = 0 / 0 gives if neither sample
// varies.
inline bool bonferroni(std::vector<double> const& p, double alpha = 0.01) {
    double const level = alpha / static_cast<double>(p.size());
    return !p.empty() && std::all_of(p.begin(), p.end(), [&](double q) { return q >= level; });
}

// The A/A calibration: tests an estimator against itself on `pairs` pairs of disjoint sets of
// `seeds` seeds. It passes if the p-values are uniform (Kolmogorov's p > 0.01) and the number of
// failed ("red") pairs is plausible at alpha 0.01: P(Binomial(pairs, 0.01) >= red) > 0.01.
// Requiring no red pair would fail a calibrated test 18% of the time at 20 pairs.
struct Calibration {
    uint32_t red;
    double ks;
    std::size_t n; // p-values
    bool pass;
};
template <class F>
Calibration aa(char const* name, F&& image, int res, std::vector<Region> const& regions,
               uint32_t pairs, uint32_t seeds) {
    std::vector<double> p;
    uint32_t red = 0;
    for (uint32_t k = 0; k < pairs; ++k) {
        Sums const a = sums(image, res, regions, 1 + 2 * k * seeds, seeds);
        Sums const b = sums(image, res, regions, 1 + (2 * k + 1) * seeds, seeds);
        std::vector<double> const q = welch_p(a, b);
        if (!bonferroni(q)) {
            auto const low = std::min_element(q.begin(), q.end());
            std::printf("  %s: pair %u red, region %zu's p %.3g\n", name, k,
                        judged(a, b)[static_cast<std::size_t>(low - q.begin())], *low);
            ++red;
        }
        p.insert(p.end(), q.begin(), q.end());
    }
    double const ks = ks_p(p);
    return {red, ks, p.size(), ks > 0.01 && (red == 0 || binomial_tail(red, pairs, 0.01) > 0.01)};
}

// The most pairs that aa can take: its seeds must stay below Rng's limit of 2^16.
constexpr uint32_t max_pairs(uint32_t seeds) {
    return ((1u << 16) - 1) / (2 * seeds);
}

// Runs and prints aa for each estimator whose name contains `only`. True if all passed.
inline bool aa_all(std::vector<Estimator> const& e, char const* only, int res,
                   std::vector<Region> const& regions, uint32_t pairs, uint32_t seeds) {
    bool ok = true;
    for (Estimator const& est : e) {
        if (!std::strstr(est.name, only))
            continue;
        Calibration const c = aa(est.name, est.image, res, regions, pairs, seeds);
        std::printf("%s A/A: %u pairs, %u red; Kolmogorov p %.3g over %zu p-values: %s\n", est.name,
                    pairs, c.red, c.ks, c.n, c.pass ? "passed" : "FAILED");
        ok = ok && c.pass;
    }
    return ok;
}

} // namespace cskref::stats
