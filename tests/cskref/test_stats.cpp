// stats.h against values computed once, independently: p by mpmath 1.4's regularized
// incomplete beta at 40 digits, the t and nu of SciPy 1.18's ttest_ind (equal_var False) and
// ttest_rel, and the rest as each test says.
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

#include <gtest/gtest.h>

#include "stats.h"

using namespace cskref::stats;

TEST(Stats, StudentTwoSidedP) {
    struct {
        double t, nu, p;
    } const pins[] = {
        {2.0, 10.0, 0.073388034770740365618},   // the fraction directly
        {0.5, 10.0, 0.62789360574297294271},    // through DLMF 8.17.4
        {-3.5, 17.3, 0.0026847883705142939034}, // a Welch-Satterthwaite nu
        {6.0, 62.0, 1.1132157152978694976e-7},
        {1.0, 1.0, 0.5}, // Cauchy's
        {0.0, 5.0, 1.0},
    };
    for (auto const& c : pins)
        EXPECT_NEAR(p_value({c.t, c.nu}), c.p, 1e-12 * c.p) << "t " << c.t << ", nu " << c.nu;
}

TEST(Stats, WelchAndPaired) {
    T const w = welch(moments({1, 2, 3, 4, 6}), moments({2, 4, 4, 5, 7, 9}));
    EXPECT_NEAR(w.t, -1.4791660211635056026, 1e-14);
    EXPECT_NEAR(w.nu, 8.9757281553398058252, 1e-13);
    EXPECT_NEAR(p_value(w), 0.17331264150390659081, 1e-14);
    std::vector<double> const a{1.0, 2.5, 3.0, 4.5, 6.0}, b{1.5, 2.0, 3.5, 5.5, 7.5};
    T const d = paired(a, b);
    EXPECT_NEAR(d.t, -1.8090680674665817359, 1e-14);
    EXPECT_EQ(d.nu, 4.0);
    EXPECT_NEAR(paired_p({a}, {b}).at(0), 0.14470399860633043,
                1e-14); // ttest_rel's p, the total always judged
    // 1.96 sd(D) / sqrt(5) / mean(b), where sd(D) / sqrt(5) = mean(D) / t = -0.6 / t
    EXPECT_NEAR(ratio(a, b, true).ci95, 1.96 * 0.6 / 1.8090680674665817359 / 4.0, 1e-14);
}

TEST(Stats, BonferroniAndRegions) {
    EXPECT_TRUE(bonferroni({0.5, 0.007})); // 0.01 / 2
    EXPECT_FALSE(bonferroni({0.5, 0.004}));
    EXPECT_FALSE(bonferroni({0.5, std::numeric_limits<double>::quiet_NaN()}));
    EXPECT_FALSE(bonferroni({p_value(welch(moments({1, 1}), moments({1, 1})))})); // 0 / 0
    EXPECT_FALSE(bonferroni({}));

    std::vector<csk::Vec3f> img(16);
    for (std::size_t i = 0; i < img.size(); ++i)
        img[i] = {static_cast<float>(i), 0.0f, 2.0f};
    EXPECT_EQ(sum(img, 4, {1, 0, 3, 2}, 0), 1.0 + 2.0 + 5.0 + 6.0);
    EXPECT_EQ(sum(img, 4, {1, 0, 3, 2}, 2), 8.0);
}

// D against SciPy 1.18's kstest, p against its kolmogorov (the limiting distribution), on
// n values of frac(i / golden ratio)^q, i = 1..n: either series of ks_p.
TEST(Stats, KolmogorovP) {
    struct {
        int n;
        double q, p;
    } const pins[] = {
        {400, 1.08, 0.846177688538855},     // sqrt(n) D 0.613
        {1300, 0.9, 0.030388547272204487},  // 1.447
        {400, 1.25, 0.0073191621224013735}, // 1.675
    };
    for (auto const& c : pins) {
        std::vector<double> x;
        for (int i = 1; i <= c.n; ++i)
            x.push_back(std::pow(std::fmod(i * 0.6180339887498949, 1.0), c.q));
        EXPECT_NEAR(ks_p(x), c.p, 1e-10 * c.p) << "n " << c.n << ", q " << c.q;
    }
    EXPECT_TRUE(std::isnan(ks_p({0.2, std::numeric_limits<double>::quiet_NaN(), 0.7})));
}

// Against SciPy 1.18's binom.sf(k - 1, n, x).
TEST(Stats, BinomialTail) {
    EXPECT_NEAR(binomial_tail(1, 20, 0.01), 0.18209306240276915, 1e-14);
    EXPECT_NEAR(binomial_tail(3, 20, 0.01), 0.0010035761681001167, 1e-16);
    EXPECT_NEAR(binomial_tail(1, 200, 0.01), 0.8660203251420381, 1e-14); // through 8.17.4
    EXPECT_NEAR(binomial_tail(5, 140, 0.01), 0.013740814281884305, 1e-15);
}

// The total, then 4 x 4 bins in rows from the bottom, which tile the image.
TEST(Stats, Grid) {
    std::vector<Region> const r = grid(8, 4);
    ASSERT_EQ(r.size(), 17u);
    std::vector<csk::Vec3f> img(64);
    for (std::size_t i = 0; i < img.size(); ++i)
        img[i] = csk::Vec3f(static_cast<float>(i * i));
    double bins = 0.0;
    for (std::size_t k = 1; k < r.size(); ++k)
        bins += sum(img, 8, r[k], 1);
    EXPECT_EQ(bins, sum(img, 8, r[0], 1));
    EXPECT_EQ(sum(img, 8, r[2], 0), 2.0 * 2 + 3 * 3 + 10 * 10 + 11 * 11);
}

// The total always, and the regions holding at least 1e-3 of the pooled total.
TEST(Stats, Judged) {
    Sums const a{{10.0, 12.0}, {0.02, 0.0}, {0.02, 0.02}},
        b{{11.0, 11.0}, {0.0, 0.0}, {0.03, 0.01}};
    EXPECT_EQ(judged(a, b), (std::vector<std::size_t>{0, 2}));
    EXPECT_EQ(welch_p(a, b).size(), 2u);
}

// The border's largest mean of 2 pixels in a row over the largest pixel.
TEST(Stats, EdgePeak) {
    std::vector<csk::Vec3f> img(16, csk::Vec3f(1e-5f));
    img[5] = csk::Vec3f(2.0f);
    img[13] = csk::Vec3f(1e-3f, 0.0f, 0.0f); // the top row's first pair
    EXPECT_FLOAT_EQ(static_cast<float>(edge_peak(img, 4, 2)), (1e-3f + 1e-5f) / 4.0f);
    EXPECT_FLOAT_EQ(static_cast<float>(edge_peak(img, 4, 1)), 1e-3f / 2.0f);
    EXPECT_FLOAT_EQ(static_cast<float>(edge_peak(img, 4, 2, 1)), 1e-5f / 2.0f);
}
