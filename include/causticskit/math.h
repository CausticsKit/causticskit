// The core's math: vectors, frames, bounds, disk samples, piecewise-constant distributions and
// a stream pick.
#pragma once

#include <causticskit/common.h>

#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

CSK_NAMESPACE_BEGIN

template <typename T> inline constexpr T pi = T(3.14159265358979323846);
template <typename T> inline constexpr T two_pi = T(6.28318530717958647692);

namespace detail {

// std::min, std::max and std::clamp, usable on a device without --expt-relaxed-constexpr.
// Every min( and max( in the public headers is parenthesized, so <windows.h>'s macros
// without NOMINMAX leave them alone (Boost's guideline).
template <class T> CSK_HD constexpr T(min)(T a, T b) {
    return b < a ? b : a;
}
template <class T> CSK_HD constexpr T(max)(T a, T b) {
    return a < b ? b : a;
}
template <class T> CSK_HD constexpr T clamp(T v, T lo, T hi) {
    return v < lo ? lo : hi < v ? hi : v;
}

// C++20's std::type_identity_t: a parameter of this type takes no part in deduction.
template <class T> struct identity {
    using type = T;
};
template <class T> using identity_t = typename identity<T>::type;

// The largest float below 1.
inline constexpr float one_minus_epsilon = 0x1.fffffep-1f;

// std::isfinite is not device-clean; a NaN fails the comparison too.
CSK_HD inline bool is_finite(float x) {
    return std::abs(x) <= 3.4028235e38f;
}

} // namespace detail

template <typename T> struct Vec2 {
    T x{}, y{};

    constexpr Vec2() = default;
    CSK_HD constexpr explicit Vec2(T s) : x(s), y(s) {}
    CSK_HD constexpr Vec2(T x_, T y_) : x(x_), y(y_) {}

    // Selects, as pbrt-v4's Tuple2 and Tuple3: (&x)[i] is undefined past x.
    CSK_HD constexpr T operator[](int i) const { return i == 0 ? x : y; }
    CSK_HD constexpr T& operator[](int i) { return i == 0 ? x : y; }
};

template <typename T> struct Vec3 {
    T x{}, y{}, z{};

    constexpr Vec3() = default;
    CSK_HD constexpr explicit Vec3(T s) : x(s), y(s), z(s) {}
    CSK_HD constexpr Vec3(T x_, T y_, T z_) : x(x_), y(y_), z(z_) {}

    CSK_HD constexpr T operator[](int i) const { return i == 0 ? x : i == 1 ? y : z; }
    CSK_HD constexpr T& operator[](int i) { return i == 0 ? x : i == 1 ? y : z; }
};

using Vec2f = Vec2<float>;
using Vec3f = Vec3<float>;

template <typename T> CSK_HD constexpr Vec2<T> operator*(Vec2<T> a, T s) {
    return {a.x * s, a.y * s};
}

template <typename T> CSK_HD constexpr Vec3<T> operator+(Vec3<T> a, Vec3<T> b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}
template <typename T> CSK_HD constexpr Vec3<T> operator-(Vec3<T> a, Vec3<T> b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}
template <typename T> CSK_HD constexpr Vec3<T> operator*(Vec3<T> a, Vec3<T> b) {
    return {a.x * b.x, a.y * b.y, a.z * b.z};
}
template <typename T> CSK_HD constexpr Vec3<T> operator*(Vec3<T> a, T s) {
    return {a.x * s, a.y * s, a.z * s};
}
template <typename T> CSK_HD constexpr Vec3<T> operator*(T s, Vec3<T> a) {
    return {s * a.x, s * a.y, s * a.z};
}
template <typename T> CSK_HD constexpr Vec3<T> operator/(Vec3<T> a, T s) {
    return {a.x / s, a.y / s, a.z / s};
}
template <typename T> CSK_HD constexpr Vec3<T> operator-(Vec3<T> a) {
    return {-a.x, -a.y, -a.z};
}
template <typename T> CSK_HD constexpr bool operator==(Vec3<T> a, Vec3<T> b) {
    return a.x == b.x && a.y == b.y && a.z == b.z;
}
template <typename T> CSK_HD constexpr bool operator!=(Vec3<T> a, Vec3<T> b) {
    return !(a == b);
}

template <typename T> CSK_HD constexpr T dot(Vec3<T> a, Vec3<T> b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
template <typename T> CSK_HD constexpr Vec3<T> cross(Vec3<T> a, Vec3<T> b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
template <typename T> CSK_HD constexpr T length_squared(Vec3<T> a) {
    return dot(a, a);
}
template <typename T> CSK_HD inline T length(Vec3<T> a) {
    return std::sqrt(length_squared(a));
}
template <typename T> CSK_HD constexpr Vec3<T>(min)(Vec3<T> a, Vec3<T> b) {
    return {(detail::min)(a.x, b.x), (detail::min)(a.y, b.y), (detail::min)(a.z, b.z)};
}
template <typename T> CSK_HD constexpr Vec3<T>(max)(Vec3<T> a, Vec3<T> b) {
    return {(detail::max)(a.x, b.x), (detail::max)(a.y, b.y), (detail::max)(a.z, b.z)};
}
template <typename T> CSK_HD constexpr T max_component(Vec3<T> a) {
    return (detail::max)((detail::max)(a.x, a.y), a.z);
}

namespace detail {
// f(a[i], b[i]) for each channel: records.h's functors write a channel's arithmetic once, in one
// expression, so that a Vec3f contracts as a Spectrum<3> does and as their scalar forms did.
template <typename T, class F> CSK_HD constexpr Vec3<T> each(Vec3<T> a, Vec3<T> b, F f) {
    return {f(a.x, b.x), f(a.y, b.y), f(a.z, b.z)};
}
} // namespace detail

// N samples of a spectrum, a spectral host's channels where an RGB host's are a Vec3f
// (records.h): pbrt-v4's SampledSpectrum (util/spectrum.h), element-wise. Through detail::each and
// dot, records.h's functors give a Spectrum<3> a Vec3f's bits, fused or not.
template <std::size_t N> struct Spectrum {
    float v[N] = {};

    constexpr Spectrum() = default;
    CSK_HD constexpr explicit Spectrum(float s) {
        for (float& x : v)
            x = s;
    }
    template <class... T, class = std::enable_if_t<sizeof...(T) == N && (N > 1)>>
    CSK_HD constexpr Spectrum(T... x) : v{static_cast<float>(x)...} {}

    CSK_HD constexpr float operator[](int i) const { return v[i]; }
    CSK_HD constexpr float& operator[](int i) { return v[i]; }
};

namespace detail {
template <std::size_t N, class F>
CSK_HD constexpr Spectrum<N> each(Spectrum<N> a, Spectrum<N> const& b, F f) {
    for (std::size_t i = 0; i < N; ++i)
        a.v[i] = f(a.v[i], b.v[i]);
    return a;
}
} // namespace detail

template <std::size_t N> CSK_HD constexpr Spectrum<N> operator+(Spectrum<N> a, Spectrum<N> b) {
    return detail::each(a, b, [](float x, float y) { return x + y; });
}
template <std::size_t N> CSK_HD constexpr Spectrum<N> operator-(Spectrum<N> a, Spectrum<N> b) {
    return detail::each(a, b, [](float x, float y) { return x - y; });
}
template <std::size_t N> CSK_HD constexpr Spectrum<N> operator*(Spectrum<N> a, Spectrum<N> b) {
    return detail::each(a, b, [](float x, float y) { return x * y; });
}
template <std::size_t N> CSK_HD constexpr Spectrum<N> operator*(Spectrum<N> a, float s) {
    return a * Spectrum<N>(s);
}
template <std::size_t N> CSK_HD constexpr Spectrum<N> operator*(float s, Spectrum<N> a) {
    return Spectrum<N>(s) * a;
}
template <std::size_t N> CSK_HD constexpr Spectrum<N> operator/(Spectrum<N> a, float s) {
    return detail::each(a, a, [s](float x, float) { return x / s; });
}
template <std::size_t N> CSK_HD constexpr Spectrum<N> operator-(Spectrum<N> a) {
    return detail::each(a, a, [](float x, float) { return -x; });
}
// As Vec3's dot for N = 3, whatever the contraction.
template <std::size_t N> CSK_HD constexpr float dot(Spectrum<N> const& a, Spectrum<N> const& b) {
    if constexpr (N == 1) {
        return a.v[0] * b.v[0];
    } else {
        float s = a.v[0] * b.v[0] + a.v[1] * b.v[1];
        for (std::size_t i = 2; i < N; ++i)
            s += a.v[i] * b.v[i];
        return s;
    }
}

// Orthonormal basis about a unit normal (Duff et al., JCGT 2017).
struct Frame {
    Vec3f t, b, n;

    Frame() = default;
    CSK_HD explicit Frame(Vec3f normal) : n(normal) {
        float sign = std::copysign(1.0f, n.z);
        float a = -1.0f / (sign + n.z);
        float c = n.x * n.y * a;
        t = Vec3f(1.0f + sign * n.x * n.x * a, sign * c, -sign * n.x);
        b = Vec3f(c, sign + n.y * n.y * a, -n.y);
    }
    CSK_HD Vec3f to_local(Vec3f v) const { return {dot(v, t), dot(v, b), dot(v, n)}; }
    CSK_HD Vec3f to_world(Vec3f v) const { return v.x * t + v.y * b + v.z * n; }
};

namespace detail {

struct Bounds3f {
    Vec3f lo{(std::numeric_limits<float>::max)()};
    Vec3f hi{std::numeric_limits<float>::lowest()};

    CSK_HD Vec3f diagonal() const { return hi - lo; }
    CSK_HD int max_extent() const {
        Vec3f d = diagonal();
        if (d.x > d.y && d.x > d.z)
            return 0;
        return d.y > d.z ? 1 : 2;
    }
};
CSK_HD inline Bounds3f expand(Bounds3f b, Vec3f p) {
    return {(csk::min)(b.lo, p), (csk::max)(b.hi, p)};
}

// Shirley and Chiu 1997's concentric map (pbrt-v4 SampleUniformDiskConcentric).
CSK_HD inline Vec2f concentric_disk_sample(Vec2f u) {
    float a = 2.0f * u.x - 1.0f;
    float b = 2.0f * u.y - 1.0f;
    if (a == 0.0f && b == 0.0f)
        return {0.0f, 0.0f};
    float r, phi;
    if (std::abs(a) > std::abs(b)) {
        r = a;
        phi = (pi<float> / 4.0f) * (b / a);
    } else {
        r = b;
        phi = (pi<float> / 2.0f) - (pi<float> / 4.0f) * (a / b);
    }
    return {r * std::cos(phi), r * std::sin(phi)};
}

// build_cdf_1d sums blocks of kCdfBlock values in float and the blocks' totals in double:
// FABsum [Blanchard, Higham and Mary 2020], whose error does not grow with n, and whose blocks a
// device sums in parallel (a GPU guide's update). Up to kCdfBlock values it is the serial sum.
constexpr int kCdfBlock = 256;

// The block from lo: cdf[i + 1] = f[lo] / n + ... + f[i] / n, added in order.
CSK_HD inline void cdf_block(float const* f, int n, float* cdf, int lo) {
    int const hi = (min)(lo + kCdfBlock, n);
    float s = 0.0f;
    for (int i = lo; i < hi; ++i)
        cdf[i + 1] = s = s + f[i] / static_cast<float>(n);
}

// cdf[i] from its block's sum and the blocks' before it.
CSK_HD inline float cdf_value(float sum, double before, float func_int, int i, int n) {
    return func_int > 0.0f ? static_cast<float>(before + static_cast<double>(sum)) / func_int
                           : static_cast<float>(i) / static_cast<float>(n);
}

// One piecewise-constant row (pbrt-v4 PiecewiseConstant1D) over caller storage; `cdf` has
// n + 1 entries.
CSK_HD inline void build_cdf_1d(float const* f, int n, float* cdf, float& func_int) {
    cdf[0] = 0.0f;
    double total = 0.0;
    for (int lo = 0; lo < n; lo += kCdfBlock) {
        cdf_block(f, n, cdf, lo);
        total += static_cast<double>(cdf[(min)(lo + kCdfBlock, n)]);
    }
    func_int = static_cast<float>(total);
    double before = 0.0;
    for (int lo = 0; lo < n; lo += kCdfBlock) {
        int const hi = (min)(lo + kCdfBlock, n);
        float const block = cdf[hi];
        for (int i = lo + 1; i <= hi; ++i)
            cdf[i] = cdf_value(cdf[i], before, func_int, i, n);
        before += static_cast<double>(block);
    }
}

// The first of n sorted values not less than x; std::lower_bound misbehaves in device code.
CSK_HD inline int lower_bound_index(float const* v, int n, float x) {
    int lo = 0, hi = n;
    while (lo < hi) {
        int const mid = lo + (hi - lo) / 2;
        if (v[mid] < x)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}

// The first of n sorted values greater than x.
CSK_HD inline int upper_bound_index(float const* v, int n, float x) {
    int lo = 0, hi = n;
    while (lo < hi) {
        int const mid = lo + (hi - lo) / 2;
        if (!(x < v[mid]))
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}

// Continuous offset in [0,1] (1 in a heavy last bucket), its pdf and the bucket it landed in.
CSK_HD inline float sample_cdf_1d(float const* f, float const* cdf, int n, float func_int, float u,
                                  float& pdf_out, int& off) {
    // u > 0 lands only in a bucket with mass; u = 0 (or NaN) takes the first with mass, as
    // Mitsuba 3's DiscreteDistribution::sample searches from its first nonzero bin (mitsuba3
    // include/mitsuba/core/distr_1d.h:116-134 at 6ef5ef7).
    off = (u > 0.0f ? lower_bound_index(cdf, n + 1, u) : upper_bound_index(cdf, n + 1, 0.0f)) - 1;
    off = clamp(off, 0, n - 1);
    float const dv = (u - cdf[off]) / (cdf[off + 1] - cdf[off] + 1e-30f);
    pdf_out = (func_int > 0.0f) ? (f[off] / func_int) : (1.0f / static_cast<float>(n));
    return (static_cast<float>(off) + dv) / static_cast<float>(n);
}

// A piecewise-constant 2D distribution (pbrt-v4 PiecewiseConstant2D) over storage someone else
// owns: nv rows of nu, then the marginal over the rows' integrals.
struct Distribution2DView {
    float const* func = nullptr;
    float const* cdf = nullptr;
    float const* row_int = nullptr;
    float const* marg_cdf = nullptr;
    float marg_int = 0.0f;
    int nu = 0, nv = 0;

    CSK_HD float const* row(int v) const {
        return func + static_cast<size_t>(v) * static_cast<size_t>(nu);
    }
    CSK_HD float const* row_cdf(int v) const {
        return cdf + static_cast<size_t>(v) * static_cast<size_t>(nu + 1);
    }
    // UV in [0,1]^2 (1 in a heavy last cell), the joint pdf over [0,1]^2 and its cell
    // row * nu + col.
    CSK_HD Vec2f sample(Vec2f u, float& pdf_out, int& cell) const {
        float pdf_v, pdf_u;
        int r, col;
        float const v = sample_cdf_1d(row_int, marg_cdf, nv, marg_int, u.y, pdf_v, r);
        float const uu = sample_cdf_1d(row(r), row_cdf(r), nu, row_int[r], u.x, pdf_u, col);
        pdf_out = pdf_v * pdf_u;
        cell = r * nu + col;
        return {uu, v};
    }
};

// Single-sample reservoir over a stream (Chao 1982): keeps each item with probability w / sum,
// reusing the uniform as pbrt-v4's BVHLightSampler::Sample remaps it.
struct StreamPick {
    float sum = 0.0f;
    float u = 0.0f;

    CSK_HD bool add(float w) {
        if (!(w > 0.0f))
            return false;
        sum += w;
        if (sum == w)
            return true;
        float const p = w / sum;
        bool const take = u < p;
        u = take ? u / p : (u - p) / (1.0f - p);
        u = u < one_minus_epsilon ? u : one_minus_epsilon;
        return take;
    }
};

// x in [0, 2^64) rounded to the nearest integer, ties to even, as AMBER's SPFP rounds forces into
// fixed point (pmemd.cuda's fast_llrintf), so small terms sum without bias. The split into integer
// and fraction is exact, so the bits are the same on a device and on a host in any rounding mode.
// Another form of it, and one of FixedSum's add, gave wrong sums from OptiX 9.1
// (docs/conventions.md, Bits).
CSK_HD inline uint64_t round_fixed(float x) {
    uint64_t const i = static_cast<uint64_t>(x);
    float const f = x - static_cast<float>(i);
    return i + uint64_t{f > 0.5f || (f == 0.5f && (i & 1u))};
}

} // namespace detail

CSK_NAMESPACE_END
