// stats.h against values computed once, independently: p by mpmath 1.4's regularized
// incomplete beta at 40 digits, and the t and nu of SciPy 1.18's ttest_ind (equal_var False)
// and ttest_rel.
#include <cstddef>
#include <limits>
#include <vector>

#include <gtest/gtest.h>

#include "stats.h"

using namespace ocref::stats;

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
    T const d = paired({1.0, 2.5, 3.0, 4.5, 6.0}, {1.5, 2.0, 3.5, 5.5, 7.5});
    EXPECT_NEAR(d.t, -1.8090680674665817359, 1e-14);
    EXPECT_EQ(d.nu, 4.0);
}

TEST(Stats, BonferroniAndRegions) {
    EXPECT_TRUE(bonferroni({0.5, 0.007})); // 0.01 / 2
    EXPECT_FALSE(bonferroni({0.5, 0.004}));
    EXPECT_FALSE(bonferroni({0.5, std::numeric_limits<double>::quiet_NaN()}));
    EXPECT_FALSE(bonferroni({p_value(welch(moments({1, 1}), moments({1, 1})))})); // 0 / 0
    EXPECT_FALSE(bonferroni({}));

    std::vector<oc::Vec3f> img(16);
    for (std::size_t i = 0; i < img.size(); ++i)
        img[i] = {static_cast<float>(i), 0.0f, 2.0f};
    EXPECT_EQ(sum(img, 4, {1, 0, 3, 2}, 0), 1.0 + 2.0 + 5.0 + 6.0);
    EXPECT_EQ(sum(img, 4, {1, 0, 3, 2}, 2), 8.0);
}
