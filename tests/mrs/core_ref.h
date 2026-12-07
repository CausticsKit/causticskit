// Verbatim copies of the mr-sanders code (230e2ac, src/sanders/) that the core was moved
// from, for test_core.cpp's bit-for-bit parity tests. Changes: namespace mrs, SANDERS_HD
// dropped but where a device test needs it (MRS_HD), asserts dropped, members the core does
// not use left out, and the host's light and colour-space queries turned into arguments where
// marked; [[maybe_unused]] for MSVC.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <type_traits>
#include <vector>

#ifdef __CUDACC__
#define MRS_HD __host__ __device__
#else
#define MRS_HD
#endif

namespace mrs {

// ---- math/constants.h
template <typename T> inline constexpr T pi = T(3.14159265358979323846);
template <typename T> inline constexpr T two_pi = T(6.28318530717958647692);
template <typename T> inline constexpr T four_pi = T(12.56637061435917295384);
template <typename T> inline constexpr T infinity = std::numeric_limits<T>::infinity();
template <typename T> inline constexpr T max_value = std::numeric_limits<T>::max();
template <typename T> inline constexpr T lowest_value = std::numeric_limits<T>::lowest();
inline constexpr float one_minus_epsilon = 0x1.fffffep-1f;

// ---- math/vec.h
inline bool is_finite(float x) {
    return std::abs(x) <= 3.4028235e38f;
}

template <typename T> struct Vec2 {
    T x{}, y{};

    constexpr Vec2() = default;
    constexpr explicit Vec2(T s) : x(s), y(s) {}
    constexpr Vec2(T x_, T y_) : x(x_), y(y_) {}
};
template <typename T> constexpr Vec2<T> operator*(Vec2<T> a, T s) {
    return {a.x * s, a.y * s};
}

template <typename T> struct Vec3 {
    T x{}, y{}, z{};

    constexpr Vec3() = default;
    constexpr explicit Vec3(T s) : x(s), y(s), z(s) {}
    constexpr Vec3(T x_, T y_, T z_) : x(x_), y(y_), z(z_) {}

    constexpr T operator[](int i) const { return (&x)[i]; }
    constexpr T& operator[](int i) { return (&x)[i]; }
};
template <typename T> constexpr Vec3<T> operator+(Vec3<T> a, Vec3<T> b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}
template <typename T> constexpr Vec3<T> operator-(Vec3<T> a, Vec3<T> b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}
template <typename T> constexpr Vec3<T> operator*(Vec3<T> a, Vec3<T> b) {
    return {a.x * b.x, a.y * b.y, a.z * b.z};
}
template <typename T> constexpr Vec3<T> operator*(Vec3<T> a, T s) {
    return {a.x * s, a.y * s, a.z * s};
}
template <typename T> constexpr Vec3<T> operator*(T s, Vec3<T> a) {
    return {s * a.x, s * a.y, s * a.z};
}
template <typename T> constexpr Vec3<T> operator/(Vec3<T> a, T s) {
    return {a.x / s, a.y / s, a.z / s};
}
template <typename T> constexpr Vec3<T> operator-(Vec3<T> a) {
    return {-a.x, -a.y, -a.z};
}
template <typename T> constexpr T dot(Vec3<T> a, Vec3<T> b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
template <typename T> constexpr T length_squared(Vec3<T> a) {
    return dot(a, a);
}
template <typename T> MRS_HD inline T length(Vec3<T> a) {
    using std::sqrt;
    return sqrt(length_squared(a));
}
template <typename T> constexpr Vec3<T> min(Vec3<T> a, Vec3<T> b) {
    return {std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)};
}
template <typename T> constexpr Vec3<T> max(Vec3<T> a, Vec3<T> b) {
    return {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)};
}
template <typename T> constexpr T max_component(Vec3<T> a) {
    using std::max;
    return max(max(a.x, a.y), a.z);
}

using Vec2f = Vec2<float>;
using Vec3f = Vec3<float>;

// ---- math/frame.h
struct Frame {
    Vec3f t; // tangent
    Vec3f b; // bitangent
    Vec3f n; // normal

    Frame() = default;

    MRS_HD explicit Frame(Vec3f normal) : n(normal) {
        float sign = std::copysign(1.0f, n.z);
        float a = -1.0f / (sign + n.z);
        float c = n.x * n.y * a;
        t = Vec3f(1.0f + sign * n.x * n.x * a, sign * c, -sign * n.x);
        b = Vec3f(c, sign + n.y * n.y * a, -n.y);
    }

    Vec3f to_local(Vec3f v) const { return {dot(v, t), dot(v, b), dot(v, n)}; }

    MRS_HD Vec3f to_world(Vec3f v) const { return v.x * t + v.y * b + v.z * n; }
};

// ---- math/bounds.h
template <typename T> struct Bounds3 {
    Vec3<T> lo{Vec3<T>(max_value<T>)};
    Vec3<T> hi{Vec3<T>(lowest_value<T>)};

    constexpr Bounds3() = default;
    constexpr Bounds3(Vec3<T> lo_, Vec3<T> hi_) : lo(lo_), hi(hi_) {}

    constexpr Vec3<T> diagonal() const { return hi - lo; }

    // Returns the axis with the largest extent (0=x, 1=y, 2=z).
    constexpr int max_extent() const {
        Vec3<T> d = diagonal();
        if (d.x > d.y && d.x > d.z)
            return 0;
        return d.y > d.z ? 1 : 2;
    }
};
template <typename T> constexpr Bounds3<T> expand(Bounds3<T> b, Vec3<T> p) {
    return {min(b.lo, p), max(b.hi, p)};
}
using Bounds3f = Bounds3<float>;

// ---- math/sampling.h
inline Vec2f uniform_disk_sample(Vec2f u) {
    float r = std::sqrt(u.x);
    float phi = two_pi<float> * u.y;
    return {r * std::cos(phi), r * std::sin(phi)};
}

MRS_HD inline Vec2f concentric_disk_sample(Vec2f u) {
    // Remap from [0,1) to [-1,1)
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

inline void build_cdf_1d(float const* f, int n, float* cdf, float& func_int) {
    cdf[0] = 0.0f;
    for (int i = 0; i < n; ++i)
        cdf[i + 1] = cdf[i] + f[i] / static_cast<float>(n);
    func_int = cdf[n];
    if (func_int > 0.0f)
        for (int i = 1; i <= n; ++i)
            cdf[i] /= func_int;
    else
        for (int i = 1; i <= n; ++i)
            cdf[i] = static_cast<float>(i) / static_cast<float>(n);
}

MRS_HD inline int lower_bound_index(float const* v, int n, float x) {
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

inline int upper_bound_index(float const* v, int n, float x) {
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

MRS_HD inline float sample_cdf_1d(float const* f, float const* cdf, int n, float func_int, float u,
                                  float& pdf_out, int& off) {
    off = lower_bound_index(cdf, n + 1, u) - 1;
    off = std::clamp(off, 0, n - 1);
    float const dv = (u - cdf[off]) / (cdf[off + 1] - cdf[off] + 1e-30f);
    pdf_out = (func_int > 0.0f) ? (f[off] / func_int) : (1.0f / static_cast<float>(n));
    return (static_cast<float>(off) + dv) / static_cast<float>(n);
}

struct Distribution2DView {
    float const* func = nullptr;     // nv rows of nu
    float const* cdf = nullptr;      // nv rows of nu + 1
    float const* row_int = nullptr;  // each row's integral, which the marginal is over
    float const* marg_cdf = nullptr; // nv + 1
    float marg_int = 0.0f;
    int nu = 0, nv = 0;

    MRS_HD float const* row(int v) const {
        return func + static_cast<size_t>(v) * static_cast<size_t>(nu);
    }
    MRS_HD float const* row_cdf(int v) const {
        return cdf + static_cast<size_t>(v) * static_cast<size_t>(nu + 1);
    }

    // UV in [0,1)^2, the joint pdf w.r.t. [0,1]^2 area, and its cell row * nu + col.
    MRS_HD Vec2f sample(Vec2f u, float& pdf_out, int& cell) const {
        float pdf_v, pdf_u;
        int r, col;
        float const v = sample_cdf_1d(row_int, marg_cdf, nv, marg_int, u.y, pdf_v, r);
        float const uu = sample_cdf_1d(row(r), row_cdf(r), nu, row_int[r], u.x, pdf_u, col);
        pdf_out = pdf_v * pdf_u;
        cell = r * nu + col;
        return {uu, v};
    }
};

struct Distribution2D {
    std::vector<float> func, cdf, row_int, marg_cdf;
    float marg_int = 0.0f;
    int nu = 0, nv = 0;

    Distribution2D() = default;
    Distribution2D(std::vector<float> const& d, int nu_, int nv_)
        : func(d), cdf(static_cast<size_t>(nv_) * static_cast<size_t>(nu_ + 1)),
          row_int(static_cast<size_t>(nv_)), marg_cdf(static_cast<size_t>(nv_) + 1), nu(nu_),
          nv(nv_) {
        for (int v = 0; v < nv; ++v)
            build_cdf_1d(func.data() + static_cast<size_t>(v) * static_cast<size_t>(nu), nu,
                         cdf.data() + static_cast<size_t>(v) * static_cast<size_t>(nu + 1),
                         row_int[static_cast<size_t>(v)]);
        build_cdf_1d(row_int.data(), nv, marg_cdf.data(), marg_int);
    }

    Distribution2DView view() const {
        return {func.data(), cdf.data(), row_int.data(), marg_cdf.data(), marg_int, nu, nv};
    }
};

// ---- lights/reservoir.h
struct StreamPick {
    float sum = 0.0f;
    float u = 0.0f;

    MRS_HD bool add(float w) {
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

// ---- color/color.h; RenderSpace holds y alone
struct Color3f {
    float r{}, g{}, b{};

    constexpr Color3f() = default;
    constexpr explicit Color3f(float v) : r(v), g(v), b(v) {}
    constexpr Color3f(float r_, float g_, float b_) : r(r_), g(g_), b(b_) {}
};
struct RenderSpace {
    Vec3f y; // luminance weights
};
#ifdef __CUDA_ARCH__
// Each module answers from its own launch parameters.
__device__ RenderSpace render_space();
#else
inline RenderSpace g_render_space{{0.2722f, 0.6741f, 0.0537f}}; // kRenderAcescg, the default
inline RenderSpace const& render_space() {
    return g_render_space;
}
#endif
MRS_HD inline float luminance(Color3f c) {
    Vec3f const y = render_space().y;
    return y.x * c.r + y.y * c.g + y.z * c.b;
}

// ---- render/caustics/photon_time.h
struct PhotonTime {
    float t = 0.0f;
    float h = 1.0f;
};

MRS_HD inline float time_kernel(PhotonTime const* d, float u) {
    if (!d || !(u >= 0.0f) || !(d->h > 0.0f && d->h < 1.0f))
        return 1.0f;
    int const n = (std::abs(u - d->t) < d->h) + (u + d->t < d->h) + (2.0f - u - d->t < d->h);
    return static_cast<float>(n) / (2.0f * d->h);
}

// ---- render/caustics/photon_tree.h
struct SurfacePhoton {
    Vec3f pos;
    Vec3f dir_in;
    Color3f flux; // power carried (already normalised)

    // Its kernel radius, and the widest in its kd-tree range.
    float radius = 0.f;
    float reach = 0.f;

    uint32_t guide_pair = 0xFFFFFFFFu;
    uint16_t guide_cell = 0u;

    uint16_t axis : 2 = 0;       // its range's split axis
    uint16_t refracted : 1 = 0;  // its last caster refracted it (CausticChain::refracted)
    uint16_t chain : 12 = 0;     // its bounces past the first (chain_count)
    uint16_t backfacing : 1 = 0; // it reached its surface from behind (HitRecord's)

    float light_pdf = 0.f;
};
static_assert(sizeof(SurfacePhoton) == 56, "a kd-tree node, shared with the device");

struct PhotonQuery {
    bool found = false;
    Vec3f dir_in{};
    Color3f flux{};
    uint32_t guide_pair = 0xFFFFFFFFu;
    uint32_t guide_cell = 0u;
    float light_pdf = 0.f;
    uint8_t refracted = 0;
    uint8_t backfacing = 0;
    uint16_t chain = 0;
};

inline constexpr uint32_t kPhotonLeaf = 8;

struct PhotonMapView {
    SurfacePhoton const* photons = nullptr;
    uint32_t n_photons = 0;
    PhotonTime const* times = nullptr; // a timed pass's, one a photon
};

template <class Reach2, class Visit>
inline void walk_photons(PhotonMapView const& m, Vec3f x, Reach2&& reach2, Visit&& visit) {
    // `off`: x's per-axis distance to the range (Arya & Mount 1993).
    struct Range {
        uint32_t lo, hi;
        Vec3f off;
    };
    Range todo[2 * 32 + 2]; // two a level, and no tree is deeper than 32
    int top = 0;
    if (m.n_photons)
        todo[top++] = {0u, m.n_photons, Vec3f{0.0f, 0.0f, 0.0f}};
    while (top > 0) {
        Range const r = todo[--top];
        uint32_t const mid = r.lo + (r.hi - r.lo) / 2;
        if (!(length_squared(r.off) < reach2(mid)))
            continue;
        if (r.hi - r.lo <= kPhotonLeaf) {
            for (uint32_t i = r.lo; i < r.hi; ++i)
                visit(i, length_squared(m.photons[i].pos - x));
            continue;
        }
        SurfacePhoton const& p = m.photons[mid];
        Vec3f plane = r.off;
        plane[p.axis] = x[p.axis] - p.pos[p.axis];
        Range const below{r.lo, mid, r.off}, above{mid + 1, r.hi, r.off};
        Range near = plane[p.axis] < 0.0f ? below : above;
        Range far = plane[p.axis] < 0.0f ? above : below;
        far.off = plane;
        if (far.lo < far.hi)
            todo[top++] = far;
        todo[top++] = {mid, mid + 1, plane};
        if (near.lo < near.hi)
            todo[top++] = near;
    }
}

MRS_HD inline float seen_luminance(Color3f f, int32_t hero) {
    if (hero < 0)
        return luminance(f);
    return luminance(
        Color3f{hero == 0 ? f.r : 0.0f, hero == 1 ? f.g : 0.0f, hero == 2 ? f.b : 0.0f});
}

MRS_HD inline float photon_kernel_radius(float own, float r_g) {
    return r_g > 0.0f ? std::min(own, r_g) : own;
}

MRS_HD inline float photon_pick_weight(SurfacePhoton const& p, float d2, float r_g, int32_t hero) {
    float const r = photon_kernel_radius(p.radius, r_g);
    if (!(d2 < r * r))
        return 0.0f;
    return seen_luminance(p.flux, hero) * 3.0f * (1.0f - std::sqrt(d2) / r) / (pi<float> * r * r);
}

MRS_HD inline PhotonQuery photon_picked(SurfacePhoton const& p, float sum, int32_t hero) {
    float const s = sum / seen_luminance(p.flux, hero);
    PhotonQuery q;
    q.found = true;
    q.dir_in = p.dir_in;
    q.flux = Color3f{p.flux.r * s, p.flux.g * s, p.flux.b * s};
    q.guide_pair = p.guide_pair;
    q.guide_cell = p.guide_cell;
    q.light_pdf = p.light_pdf;
    q.refracted = p.refracted;
    q.backfacing = p.backfacing;
    q.chain = p.chain;
    return q;
}

inline PhotonQuery photon_query(PhotonMapView const& m, Vec3f x, float u_pick, float r_g, float u,
                                int32_t hero) {
    auto const reach2 = [&](uint32_t i) {
        float const r = photon_kernel_radius(m.photons[i].reach, r_g);
        return r * r;
    };
    StreamPick pick{0.0f, u_pick};
    SurfacePhoton const* chosen = nullptr;
    walk_photons(m, x, reach2, [&](uint32_t i, float d2) {
        float const w = photon_pick_weight(m.photons[i], d2, r_g, hero) *
                        time_kernel(m.times ? m.times + i : nullptr, u);
        if (pick.add(w))
            chosen = &m.photons[i];
    });
    return chosen ? photon_picked(*chosen, pick.sum, hero) : PhotonQuery{};
}

// ---- render/bounce_kernel.h
inline constexpr int kCausticNp = 16;
inline constexpr int32_t kMaxCausticBounces = 16;

MRS_HD inline float caustic_light_weight(float pb, float pl) {
    return 1.0f / (1.0f + kCausticNp * pl / pb);
}

MRS_HD inline float caustic_photon_weight(float pb, float pl) {
    return 1.0f / (1.0f + pb / (kCausticNp * pl));
}

struct CausticChain {
    float pb = 0.0f;
    int32_t length = -1;   // casters since the receiver; -1 = none
    uint8_t caster = 0;    // the latest of them is a caster
    uint8_t medium = 0;    // the receiver was a medium scatter: beams, not photons
    uint8_t refracted = 0; // the caster next to the receiver refracted (caustic_aov)
    uint8_t held = 0;      // photons or beams render its paths too: its receiver takes them
};

inline CausticChain caustic_chain_through(CausticChain c) {
    if (c.length >= 0) {
        ++c.length;
        c.caster = 1;
    }
    return c;
}

inline CausticChain caustic_chain_through(CausticChain c, bool refraction) {
    if (c.length == 0)
        c.refracted = refraction;
    return caustic_chain_through(c);
}

inline void caustic_chain_step(CausticChain& c, bool has_nondelta, bool receives, bool is_delta,
                               float pdf, bool caster, bool refraction) {
    c = caster ? caustic_chain_through(c, refraction)
               : CausticChain{pdf, has_nondelta && !is_delta ? 0 : -1, 0, 0, 0, receives};
}

MRS_HD inline float caustic_pl(float light_pdf, float bsdf_pdf, bool bsdf_delta) {
    return bsdf_delta || light_pdf < bsdf_pdf ? light_pdf : bsdf_pdf;
}

inline void caustic_chain_scatter(CausticChain& c, float pb) {
    c = CausticChain{pb, 0, 0, 1, 0, 1};
}

inline bool caustic_chain_lit(CausticChain const& c) {
    return c.held && c.length >= 1 && c.length < kMaxCausticBounces && c.caster;
}

// ---- render/caustics/caustic_tags.h
inline constexpr int kGuideRes = 16;
inline constexpr int kGuideCells = kGuideRes * kGuideRes;

struct CausticPair {
    uint32_t light_id;
    uint32_t target_object; // caster object index (for first-hit rejection)
    Vec3f target_center;
    float target_radius;
    float prior;         // its share by importance (sec 4.2)
    bool infinite_light; // env/distant: don't re-aim the emission direction
};

struct CausticGuidingView {
    CausticPair const* pairs = nullptr;
    uint32_t n_pairs = 0;
    Distribution2DView table;
};

MRS_HD inline uint64_t quantize_visibility(float weight) {
    constexpr float kFix = 16777216.0f; // 2^24, so the product is exact in float
    if (!(weight > 0.0f))
        return 0;
    return static_cast<uint64_t>(std::min(weight, 1e6f) * kFix);
}

// ---- render/caustics/caustic_guiding.cpp CausticGuiding::build: one pair's importance
// before its 1e-8 floor; the caster's sphere and the light's power `lp` and mean pdf
// `p_avg` are arguments.
inline float pair_importance(Vec3f center, float radius, Vec3f camera_pos, float lp, float p_avg) {
    float d_cam = length(center - camera_pos);
    float sin_t = (d_cam > radius) ? (radius / d_cam) : 1.0f;
    float cos_t = std::sqrt(std::max(0.f, 1.f - sin_t * sin_t));
    float omega_o = two_pi<float> * (1.0f - cos_t);
    float S_lo = 1.0f / (1.0f + 1.0f / (p_avg * p_avg));
    float w_lo = lp / p_avg;
    return omega_o * S_lo * w_lo;
}

// ---- lights/light.h
struct SceneSphere {
    Vec3f center{0, 0, 0};
    float radius = 1.0f;
};

// ---- render/caustics/photon_kernel.h sample_guided_emission. The light's queries are
// arguments (`light_dir`: sample_photon_dir's e->dir; `light_point`: photon_origin's o.p),
// `power_scale` is what multiplies e->power or I, and the host's own steps (the intensity
// test, the disk light's offset, offset_ray_origin) are left out.
struct GuidedEmission {
    Vec3f origin;
    Vec3f dir;
    float power_scale;
    uint32_t light_id;
    uint32_t pair_index;
    uint32_t cell; // table cell that produced this photon
    uint32_t target_object;
    float cone_radius;
    float cone_spread;
};

MRS_HD inline std::optional<GuidedEmission> sample_guided_emission(CausticGuidingView const& gv,
                                                                   SceneSphere const& scene_sphere,
                                                                   Vec2f u_table, Vec3f light_dir,
                                                                   Vec3f light_point) {
    if (gv.n_pairs == 0)
        return std::nullopt;

    // The pair, a point in its tile, and their joint density (eqs. 3-4).
    float pdf;
    int cell;
    Vec2f w = gv.table.sample(u_table, pdf, cell);
    auto const n = static_cast<float>(gv.n_pairs);
    auto const pidx = static_cast<uint32_t>(cell) / kGuideCells;
    float const density = pdf / n;
    w.y = w.y * n - static_cast<float>(pidx);
    CausticPair const& pr = gv.pairs[pidx];

    GuidedEmission g;
    g.light_id = pr.light_id;
    g.pair_index = pidx;
    g.cell = static_cast<uint32_t>(cell) % kGuideCells;
    g.target_object = pr.target_object;

    // An infinite light's photon crosses a disk over the caster, from outside the scene.
    if (pr.infinite_light) {
        Vec2f const d = concentric_disk_sample(w) * pr.target_radius;
        Vec3f const disk = pr.target_center + Frame(light_dir).to_world({d.x, d.y, 0.f});
        float const back =
            std::max(0.f, dot(disk - scene_sphere.center, light_dir) + scene_sphere.radius);
        g.origin = disk - light_dir * back;
        g.dir = light_dir;
        g.power_scale = pi<float> * pr.target_radius * pr.target_radius / density;
        g.cone_radius = pr.target_radius / std::sqrt(density);
        g.cone_spread = 0.0f;
        return g;
    }

    // A cone at the caster's bounds, or the sphere from inside; `cone` is 1 - cos.
    Vec3f const to_c = pr.target_center - light_point;
    float const dist = length(to_c);
    float cone = 2.f;
    if (dist > pr.target_radius) {
        float const s2 = (pr.target_radius / dist) * (pr.target_radius / dist);
        cone = s2 / (1.f + std::sqrt(1.f - s2));
    }

    float const cos_t = 1.f - w.x * cone;
    float const sin_t = std::sqrt(std::max(0.f, 1.f - cos_t * cos_t));
    float const phi = two_pi<float> * w.y;
    Vec3f const dir = Frame(dist > 0.f ? to_c / dist : Vec3f{0.f, 0.f, 1.f})
                          .to_world({sin_t * std::cos(phi), sin_t * std::sin(phi), cos_t});

    g.origin = light_point;
    g.dir = dir;
    g.power_scale = two_pi<float> * cone / density;
    g.cone_radius = 0.0f;
    g.cone_spread = std::sqrt(2.f * cone / density);
    return g;
}

// ---- render/caustics/photon_kernel.h photon_scatter: the roulette's survival chance
// (`scattered` is p.throughput * bsdf.f_over_pdf) and the adjoint's eta^2.
MRS_HD inline float roulette_q(Vec3f throughput, Vec3f scattered) {
    return std::min(1.f, max_component(scattered) / max_component(throughput));
}
MRS_HD inline Vec3f adjoint_f_over_pdf(Vec3f f_over_pdf, float eta) {
    return f_over_pdf * (eta * eta);
}

// ---- shading/phase.h HGPhase
struct HGPhase {
    float g; // anisotropy in [-1, 1]; > 0 scatters forward

    MRS_HD explicit HGPhase(float g_ = 0.0f) noexcept
        : g(std::abs(g_) < 1e-3f ? 0.f : std::copysign(std::min(std::abs(g_), 1.f - 1e-3f), g_)) {}

    MRS_HD float eval(Vec3f wi, Vec3f wo) const noexcept {
        float const a = std::abs(g);
        float const den =
            (1.f - a) * (1.f - a) + a * length_squared(wi + std::copysign(1.f, g) * wo);
        return (1.f - a) * (1.f + a) / (four_pi<float> * den * std::sqrt(den));
    }
};

// ---- render/caustics/beam_gather.h
struct PhotonBeam {
    Vec3f p0;
    Vec3f p1;
    Color3f flux;
    float radius;
    Vec3f sigma_t;
    float light_pdf = 0.0f; // at the caster, as SurfacePhoton's

    uint32_t guide_pair = 0xFFFFFFFFu;
    uint16_t guide_cell = 0u;
    uint8_t refracted = 0; // its last caster refracted it (CausticChain::refracted)
};

struct BeamQuery {
    Vec3f origin;
    Vec3f dir;
    float t_near = 0.0f;
    float t_far = 0.0f; // at the culling distance (sec. 6.2.2) or the last cut
    Vec3f sigma_s = {0.0f, 0.0f, 0.0f};
    Vec3f sigma_t = {0.0f, 0.0f, 0.0f};
    float sigma_cull = 0.0f;
    float g = 0.0f;
    float u_width = 0.0f; // one width draw for every beam (sec. 6.2.1)
    float w_pixel = 0.0f;
    float time = 0.0f; // the camera path's, a fraction of the shutter
    bool varying = false;
    Vec3f cut = {infinity<float>, infinity<float>, infinity<float>};
};

struct BeamMerge {
    Vec3f sigma_s;
    float g;
};

struct BeamTerm {
    Vec3f scale = {0.0f, 0.0f, 0.0f};
    float mis = 0.0f;
};

MRS_HD inline Color3f beam_seen(PhotonBeam const& b, BeamTerm const& t) {
    return {b.flux.r * t.scale.x, b.flux.g * t.scale.y, b.flux.b * t.scale.z};
}

template <class At>
MRS_HD inline BeamTerm beam_estimate(PhotonBeam const& b, BeamQuery const& q,
                                     [[maybe_unused]] At const& at) {
    constexpr bool uniform = std::is_null_pointer_v<At>;
    Vec3f const bdir = b.p1 - b.p0;
    float const blen = length(bdir);
    if (blen < 1e-9f)
        return {};
    Vec3f const v = bdir / blen;
    Vec3f const u = q.dir;

    float const uv = dot(u, v);
    float const denom = 1.0f - uv * uv; // sin^2(theta) between the lines
    if (denom < 1e-5f)
        return {};

    // Closest approach: s along the beam, tc along the camera ray
    Vec3f const w0 = q.origin - b.p0;
    float const a = dot(u, w0);
    float const bb = dot(v, w0);
    float const s = (bb - uv * a) / denom;
    if (s < 0.0f || s > blen)
        return {};
    float const tc = (uv * bb - a) / denom;
    if (tc < q.t_near || tc > q.t_far)
        return {};

    // A width between the pixel's and the beam's own (sec. 6.2.1, Appendix A)
    float const w = b.radius;
    float const wp = std::min(q.w_pixel > 0.0f ? q.w_pixel : 0.05f * w, w);
    float const wr = wp + (w - wp) * std::sqrt(std::clamp(q.u_width, 0.0f, 1.0f));
    if (wr <= 1e-7f)
        return {};
    if (length((q.origin + u * tc) - (b.p0 + v * s)) >= wr)
        return {};

    float const K = 1.0f / (2.0f * wr); // box kernel, normalised
    float const sin_theta = std::sqrt(denom);
    BeamMerge m{q.sigma_s, q.g};
    if constexpr (!uniform)
        if (q.varying)
            m = at(q.origin + u * tc);
    // Toward the photon's source and toward the camera, both from the beam.
    float const hg = HGPhase{m.g}.eval(-v, -u);
    float const d_cam = std::max(0.0f, tc - q.t_near);
    auto const leg = [&](float sb, float sq, float cut) {
        return uniform || tc < cut ? std::exp(-sb * s - (sq - q.sigma_cull) * d_cam) : 0.0f;
    };
    Vec3f const Tr{leg(b.sigma_t.x, q.sigma_t.x, q.cut.x), leg(b.sigma_t.y, q.sigma_t.y, q.cut.y),
                   leg(b.sigma_t.z, q.sigma_t.z, q.cut.z)};
    // HG is its own sampling pdf, so it is the scatter's Pb.
    return {m.sigma_s * Tr * (hg * K / sin_theta), caustic_photon_weight(hg, b.light_pdf)};
}

struct BeamSum {
    static constexpr float kFix = 4294967296.0f; // 2^32, so the products are exact in float
    uint64_t fx[3] = {0, 0, 0};

    MRS_HD void add(Color3f flux, float w) {
        add_channel(fx[0], flux.r * w);
        add_channel(fx[1], flux.g * w);
        add_channel(fx[2], flux.b * w);
    }
    Color3f value() const {
        return Color3f{static_cast<float>(fx[0]) / kFix, static_cast<float>(fx[1]) / kFix,
                       static_cast<float>(fx[2]) / kFix};
    }

  private:
    MRS_HD static void add_channel(uint64_t& acc, float val) {
        if (val > 0.0f)
            acc += static_cast<uint64_t>(std::min(val, 1.0e6f) * kFix);
    }
};

// ---- render/medium_kernel.h beam_query: a uniform window's culled end before its clip
// to t_exit.
MRS_HD inline float beam_cull_end(float t_enter, float sigma_cull, float u_y) {
    return t_enter - std::log(1.0f - std::clamp(u_y, 0.0f, 0.999999f)) / sigma_cull;
}

} // namespace mrs
