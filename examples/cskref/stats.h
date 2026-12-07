// cskref's statistical judgment (plan-m4 7): an estimator's seeds reduced to region sums, two
// estimators compared region by region by Welch's t, or by a paired t where they share
// photons, a check failed by Bonferroni over the regions it judges, the A/A calibration of the
// rest by Kolmogorov's test, and a progressive estimate's RMSE slope.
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

// An estimator: its image of a seed, empty where it failed.
using Image = std::vector<csk::Vec3f>;
struct Estimator {
    char const* name;
    std::function<Image(uint32_t seed)> image;
};

// Pixels [x0, x1) x [y0, y1) of a res x res image, its rows bottom to top.
struct Region {
    int x0, y0, x1, y1;
};

// Channel c's sum over a region.
inline double sum(Image const& img, int res, Region r, int c) {
    double s = 0.0;
    for (int y = r.y0; y < r.y1; ++y)
        for (int x = r.x0; x < r.x1; ++x)
            s += static_cast<double>(img[static_cast<std::size_t>(y * res + x)][c]);
    return s;
}

// A res x res image's edge over its peak: the largest mean of w border pixels in a row, w
// dividing res, over the largest pixel. A kernel's mass stays on a sensor whose edge is at
// most 1e-4 of the peak (plan-m4 7); a mean over w pixels keeps a rare path in one pixel
// from deciding it.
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

// The image total, then a bins x bins grid of equal bins, bins dividing res.
inline std::vector<Region> grid(int res, int bins) {
    std::vector<Region> r{{0, 0, res, res}};
    int const w = res / bins;
    for (int j = 0; j < bins; ++j)
        for (int i = 0; i < bins; ++i)
            r.push_back({i * w, j * w, (i + 1) * w, (j + 1) * w});
    return r;
}

// Each region's channel-c sum over an estimator's seeds: sums[k][s] from image(first + s),
// s < seeds, a res x res image, or empty where it failed, which gives NaN.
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

// The regions a check judges: the total, region 0, and each other region holding at least
// `share` of two estimators' pooled total, whose seed sums, of many samples' hits, are near
// normal. For identically distributed normal seeds the pooled mean is independent of the t
// statistic, so Bonferroni over the regions kept holds its level (Bourgon, Gentleman & Huber
// 2010, PNAS 107(21), "Marginal Independence of Filter and Test Statistics" and "FWER:
// Bonferroni and Holm Adjustments"). The share is ours; the A/A calibration checks it.
inline std::vector<std::size_t> judged(Sums const& a, Sums const& b, double share = 1e-3) {
    auto const pooled = [&](std::size_t k) { return moments(a[k]).mean + moments(b[k]).mean; };
    std::vector<std::size_t> r{0};
    for (std::size_t k = 1; k < a.size(); ++k)
        if (pooled(k) >= share * pooled(0))
            r.push_back(k);
    return r;
}

// Each judged region's p by Welch's t between two estimators' sums.
inline std::vector<double> welch_p(Sums const& a, Sums const& b) {
    std::vector<double> p;
    for (std::size_t k : judged(a, b))
        p.push_back(p_value(welch(moments(a[k]), moments(b[k]))));
    return p;
}

// Each judged region's p by the paired t, for two estimators whose seeds share samples.
inline std::vector<double> paired_p(Sums const& a, Sums const& b) {
    std::vector<double> p;
    for (std::size_t k : judged(a, b))
        p.push_back(p_value(paired(a[k], b[k])));
    return p;
}

// Two estimators' ratio of means and its 95% half-width, by the normal approximation with
// b's mean taken as exact; `paired` where their seeds share samples.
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

// When n = 2^j, adds the relative squared errors of channel 0 of sum / n, n passes' estimate
// [KZ11 eq. 7], against `exact` to e2[j], as a mean over the points and the seeds.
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

// A progressive estimate's RMSE's log-log slope over 1, 2, 4, ..., 256 passes, from their
// mean squared errors, fitted by least squares from 4 on.
inline double slope(double const* mse) {
    double sx = 0, sy = 0, sxx = 0, sxy = 0, m = 0;
    for (int j = 2; j < 9; ++j) {
        double const x = j * std::log(2.0), y = 0.5 * std::log(mse[j]);
        sx += x, sy += y, sxx += x * x, sxy += x * y, m += 1;
    }
    return (m * sxy - sx * sy) / (m * sxx - sx * sx);
}

// Its gate at alpha = 2/3 [KZ11 eqs. 14, 19], printed after `what`.
inline bool slope_ok(char const* what, double const* mse) {
    double const s = slope(mse);
    std::printf("%s: slope %.3f, -1/3 +- 0.05 expected\n", what, s);
    return std::abs(s + 1.0 / 3.0) <= 0.05;
}

// Kolmogorov's test of n values against the uniform distribution on [0, 1]: D_n, and its p by
// the limiting distribution L(x) of sqrt(n) D_n in either series, the second for small x
// (Marsaglia, Tsang & Wang 2003, JSS 8(18), secs. 1 and 3); its error is at most about
// 0.28 / sqrt(n), so n should be in the hundreds.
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
    double s = 0.0; // L(t) sqrt(2 pi) / t below 1, 1 - L(t) above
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

// Bonferroni at family level alpha over a check's K regions: every p >= alpha / K. A check
// without regions fails, as does a NaN p, which t = 0 / 0 gives where neither sample varies
// (paired: where the differences do not): a check's regions must carry signal.
inline bool bonferroni(std::vector<double> const& p, double alpha = 0.01) {
    double const level = alpha / static_cast<double>(p.size());
    return !p.empty() && std::all_of(p.begin(), p.end(), [&](double q) { return q >= level; });
}

// plan-m4 7's A/A calibration: image(seed)'s estimator against itself on `pairs` pairs of
// disjoint sets of `seeds` seeds from 1, by welch_p and bonferroni, each red pair printed.
// Calibrated, its p-values are uniform, Kolmogorov's p > 0.01, and its red pairs as rare as
// alpha 0.01 makes them, P(Binomial(pairs, 0.01) >= red) > 0.01; plan-m4's "no family red"
// would fail a calibrated test at 20 pairs 18% of the time.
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

// The most pairs aa takes of `seeds`-seed sets: its seeds stay below the Rng's 2^16.
constexpr uint32_t max_pairs(uint32_t seeds) {
    return ((1u << 16) - 1) / (2 * seeds);
}

// aa on each estimator whose name holds `only`, printed; whether all passed.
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
