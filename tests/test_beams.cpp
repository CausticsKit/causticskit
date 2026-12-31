// Photon beam tests: beam::hit, gathers, times, failures, memory, and a host RTCDevice.
#include <causticskit/causticskit.hpp>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <random>
#include <set>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

// Part of csk_tests. With CSK_TEST_INTERNAL it is csk_beams_tests, which includes library
// internals: it tests the cut, and the gather in the kernel variant csk_tests does not run (isa.h).
#if CSK_TEST_INTERNAL
#include "beam_cut.h"
#include "device.h"
#else
#include <embree4/rtcore.h>
#if CSK_TASKING_TBB
#include <tbb/global_control.h>
#endif
#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

RTC_NAMESPACE_USE
#endif
#include "support.h"

CSK_NAMESPACE_USE

namespace {

using csk::RgbBeam;
using csk::Vec3f;
using csk::beam::Header;

float const kInf = std::numeric_limits<float>::infinity();

// A test record: unit flux, sigma_t 0.5, the pdf of a delta light.
RgbBeam record() {
    RgbBeam r;
    r.flux = Vec3f(1.f);
    r.sigma_t = Vec3f(0.5f);
    r.light_pdf = kInf;
    return r;
}

// A query over a ray segment. u_width 1 makes the gather width the beam's own width.
csk::beam::Query query(Vec3f o, Vec3f d, float t1) {
    csk::beam::Query q;
    q.origin = o;
    q.dir = d;
    q.t_far = t1;
    q.u_width = 1.f;
    q.w_pixel = 0.01f;
    return q;
}

Vec3f normalize(Vec3f v) {
    return v / length(v);
}

// A pass with the beams pushed over `blocks` blocks.
csk::BeamDeposits<RgbBeam> fill(csk::Device const& d, std::vector<Header> const& hs,
                                std::vector<csk::PhotonTime> const* ts = nullptr,
                                uint32_t blocks = 1, int64_t capacity = 0) {
    csk::BeamDeposits<RgbBeam> pass(d, {.timed = ts != nullptr, .capacity = capacity});
    std::size_t const per = (hs.size() + blocks - 1) / blocks;
    for (uint32_t b = 0; b < blocks; ++b) {
        auto block = pass.block(b);
        for (std::size_t i = b * per; i < std::min(hs.size(), (b + 1) * per); ++i)
            block.push(hs[i], record(), ts ? (*ts)[i] : csk::PhotonTime{});
    }
    return pass;
}

struct Visit {
    uint32_t i;
    CSKBeamHit h;
    float kt;
};

std::vector<Visit> gather(csk::BeamMap const& m, csk::beam::Query const& q) {
    std::vector<Visit> v;
    EXPECT_TRUE(m.gather(q, [&](uint32_t i, csk::beam::Hit const& h, float kt) {
        CSKBeamHit out;
        std::memcpy(&out, &h, sizeof(out));
        v.push_back({i, out, kt});
    }));
    std::sort(v.begin(), v.end(), [](Visit const& a, Visit const& b) { return a.i < b.i; });
    return v;
}

// Every beam that beam::hit finds, in index order. A gather must visit the same beams.
std::vector<Visit> brute_force(csk::BeamMapView<RgbBeam> const& m, csk::beam::Query const& q) {
    std::vector<Visit> v;
    for (uint32_t i = 0; i < m.n; ++i) {
        float const kt = csk::time_kernel(m.times ? m.times + i : nullptr, q.time);
        csk::beam::Hit h{};
        if (!(kt > 0.f) || !csk::beam::hit(m.headers[i], q, h, m.footprint))
            continue;
        CSKBeamHit out;
        std::memcpy(&out, &h, sizeof(out));
        v.push_back({i, out, kt});
    }
    return v;
}

void expect_same(std::vector<Visit> const& a, std::vector<Visit> const& b) {
    ASSERT_EQ(a.size(), b.size());
    for (std::size_t j = 0; j < a.size(); ++j) {
        EXPECT_EQ(a[j].i, b[j].i);
        EXPECT_EQ(std::memcmp(&a[j].h, &b[j].h, sizeof(CSKBeamHit)), 0) << "beam " << a[j].i;
        EXPECT_EQ(a[j].kt, b[j].kt);
    }
}

// A gather visits each beam that the query meets once, with the values of beam::hit, on an
// untimed map with a pixel footprint and on a timed map. Half the beams widen, so their pieces
// differ in length.
void gather_matches_brute_force(csk::Device const& d) {
    std::mt19937 rng(9);
    std::uniform_real_distribution<float> u(0.f, 1.f);
    auto const point = [&] { return Vec3f{u(rng), u(rng), u(rng)}; };
    std::vector<Header> all;
    std::vector<csk::PhotonTime> times;
    for (int i = 0; i < 3000; ++i) {
        Vec3f const p0 = point();
        all.push_back({p0, p0 + (point() - Vec3f(0.5f)) * 0.3f, 0.005f + 0.03f * u(rng) * u(rng), 0,
                       0, i % 2 ? 0.f : 0.1f * u(rng)});
        times.push_back({u(rng), 0.5f});
    }
    csk::BeamMapDesc fd;
    fd.pixel_footprint = {{0.5f, 0.5f, -2.f}, 0.003f, 0.002f}; // 0.008-0.011 wide over the cube
    csk::BeamMap untimed(d, fd), timed(d);
    double const pieces = d.stat("beam_map.pieces"), beams = d.stat("beam_map.beams");
    ASSERT_TRUE(untimed.build(fill(d, all)));
    ASSERT_TRUE(timed.build(fill(d, all, &times)));
    EXPECT_GT(d.stat("beam_map.pieces") - pieces, d.stat("beam_map.beams") - beams); // cut
    std::size_t visits = 0, timed_visits = 0;
    for (int k = 0; k < 1000; ++k) {
        auto q = query(point() * 3.f - Vec3f(1.f), normalize(point() - Vec3f(0.5f)), 3.f);
        q.u_width = u(rng);
        q.t_near = 0.5f * u(rng);
        // unknown (<= 0) twice, one among the beam radii, one above them
        float const w_pixel[] = {-1.f, 0.f, 0.04f * u(rng), 0.1f};
        q.w_pixel = w_pixel[k % 4];
        auto const all_v = gather(untimed, q);
        expect_same(all_v, brute_force(untimed.view<RgbBeam>(), q));
        visits += all_v.size();
        q.time = u(rng);
        auto const v = gather(timed, q);
        expect_same(v, brute_force(timed.view<RgbBeam>(), q));
        timed_visits += v.size();
    }
    EXPECT_GT(visits, 300u);
    EXPECT_GT(timed_visits, 100u);
}

// Edge cases of the traversal against brute force: a ray along an axis, in a face of a piece's
// box, with a zero direction, and with no end. A third of the beams lie along an axis, and forty
// copies of one beam are more than a leaf holds.
void gather_matches_brute_force_on_axes(csk::Device const& d) {
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> u(0.f, 1.f);
    auto const point = [&] { return Vec3f{u(rng), u(rng), u(rng)}; };
    auto const axis = [&] {
        Vec3f a(0.f);
        a[int(3.f * u(rng)) % 3] = u(rng) < 0.5f ? 1.f : -1.f;
        return a;
    };
    std::vector<Header> all;
    for (int i = 0; i < 900; ++i) {
        Vec3f const p0 = point();
        Vec3f const e = i % 3 ? (point() - Vec3f(0.5f)) * 0.3f : axis() * (0.3f * u(rng));
        all.push_back({p0, p0 + e, 0.01f + 0.04f * u(rng)});
    }
    Header const pile{{0.45f, 0.5f, 0.5f}, {0.55f, 0.5f, 0.5f}, 0.05f};
    all.insert(all.end(), 40, pile);
    csk::BeamMap m(d);
    ASSERT_TRUE(m.build(fill(d, all)));
    std::size_t visits[4] = {};
    for (int k = 0; k < 2000; ++k) {
        // case 1 takes a beam along an axis (every third beam)
        Header const& b =
            all[k % 4 == 1 ? 3 * std::size_t(u(rng) * 299.f) : std::size_t(u(rng) * 899.f)];
        auto q = query(b.p0 + (point() - Vec3f(0.5f)) * b.radius, axis(), 3.f);
        switch (k % 4) {
        case 0:
            q.origin = q.origin - q.dir;
            q.u_width = u(rng);
            break;
        case 1: { // the ray lies in a face of the boxes of b's pieces
            int const r = q.dir.x != 0.f ? 0 : q.dir.y != 0.f ? 1 : 2;
            int const a = b.p1.x != b.p0.x ? 0 : b.p1.y != b.p0.y ? 1 : 2;
            int const c = r != a ? 3 - r - a : (r + 1) % 3;
            // cut_pad (beam_cut.h) of a beam that is one piece
            float const pad =
                csk::detail::gamma(52) * (length(b.p0) + length(b.p1 - b.p0) + b.radius);
#if CSK_TEST_INTERNAL
            ASSERT_EQ(pad, csk::detail::cut_pad(b, {}, {0, -kInf, kInf}));
#endif
            float const reach = b.radius + pad;
            q.origin = q.origin - q.dir + (b.p1 - b.p0) * u(rng);
            q.origin[c] = b.p0[c] + (u(rng) < 0.5f ? -reach : reach);
            break;
        }
        case 2:
            q.origin = q.origin + (b.p1 - b.p0) * u(rng);
            q.dir = Vec3f(0.f);
            break;
        default: // an endless ray across the pile
            q.origin = Vec3f{0.5f, 0.5f, -1.f} + (point() - Vec3f(0.5f)) * pile.radius;
            q.dir = {0.f, 0.f, 1.f};
            q.t_far = kInf;
        }
        auto const v = gather(m, q);
        expect_same(v, brute_force(m.view<RgbBeam>(), q));
        visits[k % 4] += v.size();
    }
    EXPECT_GT(visits[0], 250u);
    EXPECT_GT(visits[1], 250u);
    EXPECT_GT(visits[2], 250u);
    EXPECT_GE(visits[3], 500u * 40u);
}

// Ties of beam::hit, on values a float holds exactly: the ends of the beam and of the segment
// are in, the kernel's edge is out, and the least beam length is in. One ulp flips each.
void gather_matches_brute_force_on_ties(csk::Device const& d) {
    csk::BeamMap m(d);
    float const least = 0x1p-50f; // sqrt(x * x) is x, so the beam at y = 0.5 has this length
    ASSERT_TRUE(
        m.build(fill(d, {{{0.25f, 0.5f, 0.5f}, {0.75f, 0.5f, 0.5f}, 0.125f},
                         {{0.f, 0.5f, 0.5f}, {least, 0.5f, 0.5f}, 0.125f},
                         {{0.f, 1.5f, 0.5f}, {std::nextafter(least, 0.f), 1.5f, 0.5f}, 0.125f}})));
    // A ray along +z through (x, y): s = x - 0.25, tc = 0.5, distance |y - 0.5|, wr = 0.125.
    auto const meets = [&](float x, float y, float t0, float t1) {
        auto q = query({x, y, 0.f}, {0.f, 0.f, 1.f}, t1);
        q.t_near = t0;
        q.w_pixel = 0.0625f;
        auto const v = gather(m, q);
        expect_same(v, brute_force(m.view<RgbBeam>(), q));
        return v.size();
    };
    EXPECT_EQ(meets(0.25f, 0.5f, 0.f, 1.f), 1u);
    EXPECT_EQ(meets(std::nextafter(0.25f, 0.f), 0.5f, 0.f, 1.f), 0u);
    EXPECT_EQ(meets(0.75f, 0.5f, 0.f, 1.f), 1u);
    EXPECT_EQ(meets(std::nextafter(0.75f, 1.f), 0.5f, 0.f, 1.f), 0u);
    EXPECT_EQ(meets(0.5f, 0.5f, 0.5f, 0.5f), 1u);
    EXPECT_EQ(meets(0.5f, 0.5f, std::nextafter(0.5f, 1.f), 1.f), 0u);
    EXPECT_EQ(meets(0.5f, 0.5f, 0.f, std::nextafter(0.5f, 0.f)), 0u);
    EXPECT_EQ(meets(0.5f, 0.625f, 0.f, 1.f), 0u);
    EXPECT_EQ(meets(0.5f, std::nextafter(0.625f, 0.f), 0.f, 1.f), 1u);
    EXPECT_EQ(meets(0.f, 0.5f, 0.f, 1.f), 1u);
    EXPECT_EQ(meets(0.f, 1.5f, 0.f, 1.f), 0u);
}

// --------------------------------------------------------------- points (B-P2D)

struct PointVisit {
    uint32_t i;
    CSKBeamPointHit h;
    float kt;
};

std::vector<PointVisit> gather(csk::BeamMap const& m, csk::Query const& q) {
    std::vector<PointVisit> v;
    EXPECT_TRUE(m.gather(q, [&](uint32_t i, csk::beam::PointHit const& h, float kt) {
        CSKBeamPointHit out;
        std::memcpy(&out, &h, sizeof(out));
        v.push_back({i, out, kt});
    }));
    std::sort(v.begin(), v.end(),
              [](PointVisit const& a, PointVisit const& b) { return a.i < b.i; });
    return v;
}

// Every beam whose kernel holds the point, in index order, through BeamMapView::visit.
std::vector<PointVisit> brute_force(csk::BeamMapView<RgbBeam> const& m, csk::Query const& q) {
    std::vector<PointVisit> v;
    for (uint32_t i = 0; i < m.n; ++i) {
        csk::beam::PointHit h{};
        float const kt = m.visit(i, q, h);
        if (!(kt > 0.f))
            continue;
        CSKBeamPointHit out;
        std::memcpy(&out, &h, sizeof(out));
        v.push_back({i, out, kt});
    }
    return v;
}

void expect_same(std::vector<PointVisit> const& a, std::vector<PointVisit> const& b) {
    ASSERT_EQ(a.size(), b.size());
    for (std::size_t j = 0; j < a.size(); ++j) {
        EXPECT_EQ(a[j].i, b[j].i);
        EXPECT_EQ(std::memcmp(&a[j].h, &b[j].h, sizeof(CSKBeamPointHit)), 0) << "beam " << a[j].i;
        EXPECT_EQ(a[j].kt, b[j].kt);
    }
}

// The ends of b and of its first pieces under the CPU cut: a piece is 16 times its starting
// width long (beam_cut.h, kCpuPieceWidths).
std::vector<float> piece_ends(Header const& b, csk::beam::PixelFootprint const& f) {
    Vec3f const v = normalize(b.p1 - b.p0);
    float const len = length(b.p1 - b.p0);
    std::vector<float> s{0.f, len};
    for (float at = 0.f; s.size() < 6;) {
        at += 16.f * csk::beam::width(b, f, b.p0 + v * at, at);
        if (!(at < len))
            break;
        s.push_back(at);
    }
    return s;
}

// A point gather visits each beam whose kernel holds the point once, with the PointHit of
// beam::hit. Points sit at the kernel's edge and at piece ends. The cube 1e4 from the origin has
// a larger piece pad.
void point_gather_matches_brute_force(csk::Device const& d) {
    std::mt19937 rng(21);
    std::uniform_real_distribution<float> u(0.f, 1.f);
    for (float const off : {0.f, 1e4f}) {
        auto const point = [&] { return Vec3f{u(rng), u(rng), u(rng)} + Vec3f(off); };
        std::vector<Header> all;
        std::vector<csk::PhotonTime> times;
        for (int i = 0; i < 3000; ++i) {
            Vec3f const p0 = point();
            Vec3f e = (Vec3f{u(rng), u(rng), u(rng)} - Vec3f(0.5f)) * 0.3f;
            if (i % 6 == 0) { // a sixth along an axis
                e = Vec3f(0.f);
                e[i % 18 / 6] = 0.3f * (u(rng) - 0.5f);
            }
            all.push_back(
                {p0, p0 + e, 0.005f + 0.03f * u(rng) * u(rng), 0, 0, i % 2 ? 0.f : 0.1f * u(rng)});
            times.push_back({u(rng), 0.5f});
        }
        csk::BeamMapDesc fd;
        fd.pixel_footprint = {{0.5f + off, 0.5f + off, 0.5f + off}, 0.01f, 0.f};
        csk::BeamMap untimed(d, fd), timed(d);
        ASSERT_TRUE(untimed.build(fill(d, all)));
        ASSERT_TRUE(timed.build(fill(d, all, &times)));
        auto const uv = untimed.view<RgbBeam>(), tv = timed.view<RgbBeam>();
        std::size_t visits = 0, timed_visits = 0, clipped = 0;
        for (int k = 0; k < 3000; ++k) {
            csk::Query q;
            if (k % 8 == 7) {
                q.x = point();
            } else {
                // a point beside beam b at s, at the kernel's edge or within it
                Header const& b = all[std::size_t(u(rng) * 2999.f)];
                auto const& f = k % 2 ? uv.footprint : tv.footprint;
                auto const ends = piece_ends(b, f);
                // s is anywhere, at a piece end, or one ulp from it
                float s = ends[std::size_t(u(rng) * float(ends.size() - 1) + 0.5f)];
                if (k % 3 == 0)
                    s = u(rng) * length(b.p1 - b.p0);
                else if (k % 3 == 1)
                    s = std::nextafter(s, u(rng) < 0.5f ? 0.f : kInf);
                Vec3f const v = normalize(b.p1 - b.p0);
                Vec3f const a = b.p0 + v * s;
                csk::Frame const fr(v);
                float const phi = csk::two_pi<float> * u(rng);
                float const edge[] = {0.999999f, 1.000001f, 1.2f * u(rng)};
                float const w = csk::beam::width(b, f, a, s);
                q.x = a + (fr.t * std::cos(phi) + fr.b * std::sin(phi)) * (w * edge[k / 3 % 3]);
            }
            float const r[] = {0.f, 0.03f * u(rng), std::numeric_limits<float>::quiet_NaN(), kInf};
            q.r = r[k / 9 % 4];
            auto const a = gather(untimed, q);
            expect_same(a, brute_force(uv, q));
            visits += a.size();
            q.time = u(rng);
            auto const t = gather(timed, q);
            expect_same(t, brute_force(tv, q));
            timed_visits += t.size();
            if (k / 9 % 4 == 1)
                clipped += a.size();
        }
        EXPECT_GT(visits, 1000u);
        EXPECT_GT(timed_visits, 400u);
        EXPECT_GT(clipped, 100u);
    }
}

// Ties of the point beam::hit, on values a float holds exactly: the beam's ends are in, the
// kernel's edge (d2 = r^2) is out, the least length is in and the least width (2^-50) is out. A
// non-finite point meets nothing.
void point_gather_matches_brute_force_on_ties(csk::Device const& d) {
    csk::BeamMap m(d);
    float const least = 0x1p-50f;
    ASSERT_TRUE(
        m.build(fill(d, {{{0.25f, 0.5f, 0.5f}, {0.75f, 0.5f, 0.5f}, 0.125f},
                         {{0.f, 0.5f, 0.5f}, {least, 0.5f, 0.5f}, 0.125f},
                         {{0.f, 1.5f, 0.5f}, {std::nextafter(least, 0.f), 1.5f, 0.5f}, 0.125f},
                         // width 0 at its start, 2^-50 at s = 0.5
                         {{0.f, 3.f, 0.5f}, {1.f, 3.f, 0.5f}, 0.f, 0, 0, 2.f * least}})));
    // The point (x, y, 0.5): s = x - 0.25 along the first beam, |y - 0.5| from its axis.
    auto const meets = [&](float x, float y, float r = 0.f) {
        csk::Query q;
        q.x = {x, y, 0.5f};
        q.r = r;
        auto const v = gather(m, q);
        expect_same(v, brute_force(m.view<RgbBeam>(), q));
        return v.size();
    };
    EXPECT_EQ(meets(0.25f, 0.5f), 1u);
    EXPECT_EQ(meets(std::nextafter(0.25f, 0.f), 0.5f), 0u);
    EXPECT_EQ(meets(0.75f, 0.5f), 1u);
    EXPECT_EQ(meets(std::nextafter(0.75f, 1.f), 0.5f), 0u);
    EXPECT_EQ(meets(0.5f, 0.625f), 0u);
    EXPECT_EQ(meets(0.5f, std::nextafter(0.625f, 0.f)), 1u);
    EXPECT_EQ(meets(0.5f, 0.5625f, 0.0625f), 0u);
    EXPECT_EQ(meets(0.5f, std::nextafter(0.5625f, 0.f), 0.0625f), 1u);
    EXPECT_EQ(meets(0.f, 0.5f), 1u);
    EXPECT_EQ(meets(0.f, 1.5f), 0u);
    EXPECT_EQ(meets(0.5f, 3.f), 0u);                      // r = 2^-50: refused
    EXPECT_EQ(meets(std::nextafter(0.5f, 1.f), 3.f), 1u); // just past it
    EXPECT_EQ(meets(0.75f, 3.f, least), 0u);
    float const nan = std::numeric_limits<float>::quiet_NaN();
    EXPECT_EQ(meets(nan, 0.5f), 0u);
    EXPECT_EQ(meets(0.5f, kInf), 0u);
    EXPECT_EQ(d.error(), CSK_ERROR_NONE);
}

} // namespace

#if CSK_TEST_INTERNAL

// Runs the gather checks on the baseline kernels (what a CPU below x86-64-v3 runs) where the
// device of this CPU picks the v3 variant.
TEST(PhotonBeams, OwnObjectMatchesBruteForce) {
    csk::Device d{csk::DeviceDesc()};
    if (d.get()->isa_level < 3)
        GTEST_SKIP() << "the device picks the library's own object, which csk_tests ran";
    d.get()->isa_level = 0;
    gather_matches_brute_force(d);
    gather_matches_brute_force_on_axes(d);
    gather_matches_brute_force_on_ties(d);
    point_gather_matches_brute_force(d);
    point_gather_matches_brute_force_on_ties(d);
}

// The cut (beam_cut.h), on values a float holds exactly: each piece is k times its starting
// width long, the first starts at -inf and the last ends at +inf. A zero width or kMaxPieces
// pieces end the cut.
TEST(PhotonBeams, CutsPiecesKWidthsLong) {
    using csk::beam::Piece;
    auto const cut = [](Header const& b, csk::beam::PixelFootprint const& f) {
        std::vector<Piece> p;
        uint32_t const n = csk::detail::cut(b, f, 16.f, 3, [&](Piece const& x) { p.push_back(x); });
        EXPECT_EQ(n, p.size());
        return p;
    };
    auto const ends = [&](Header const& b, csk::beam::PixelFootprint const& f) {
        std::vector<float> s;
        for (Piece const& x : cut(b, f)) {
            EXPECT_EQ(x.beam, 3u);
            EXPECT_TRUE(s.empty() || s.back() == x.s0);
            s.push_back(x.s0);
            s.push_back(x.s1);
        }
        s.erase(std::unique(s.begin(), s.end()), s.end()); // each cut once
        return s;
    };
    using S = std::vector<float>;
    float const inf = std::numeric_limits<float>::infinity();
    Header const along{{0.f, 0.f, 0.f}, {1.f, 0.f, 0.f}, 1.f / 64.f};
    EXPECT_EQ(ends(along, {}), (S{-inf, 0.25f, 0.5f, 0.75f, inf}));
    Header longer = along; // any remainder is a piece
    longer.p1.x = 1.f + 0x1p-20f;
    EXPECT_EQ(ends(longer, {}), (S{-inf, 0.25f, 0.5f, 0.75f, 1.f, inf}));
    Header cone = along;
    cone.cone_slope = 1.f / 16.f; // a piece that starts at s ends at 0.25 + 2 s
    EXPECT_EQ(ends(cone, {}), (S{-inf, 0.25f, 0.75f, inf}));
    Header const far{{1.f, 0.f, 0.f}, {3.f, 0.f, 0.f}, 0.f};
    csk::beam::PixelFootprint const origin{{0.f, 0.f, 0.f}, 1.f / 64.f}; // 16 widths: (1 + s) / 4
    EXPECT_EQ(ends(far, origin), (S{-inf, 0.25f, 0.5625f, 0.953125f, 1.44140625f, inf}));
    EXPECT_EQ(ends(far, {{}, 0.f, 1.f / 32.f}), (S{-inf, 0.5f, 1.f, 1.5f, inf}));
    EXPECT_EQ(ends({{0.f, 0.f, 0.f}, {1.f, 0.f, 0.f}, 0.f}, {}), (S{-inf, inf}));
    auto const capped = cut({{0.f, 0.f, 0.f}, {100.f, 0.f, 0.f}, 1e-6f}, {});
    EXPECT_EQ(capped.size(), csk::detail::kMaxPieces);
    EXPECT_EQ(capped.back().s1, inf);
}

// The axis-aligned and oriented boxes of a piece hold the kernel's disks along the piece, the
// camera point of a ray hit at any angle, and the points a point hit accepts at the rims of the
// end disks. Some points lie outside the unpadded boxes, so the pad of cut_pad is needed.
TEST(PhotonBeams, PieceBoxesHoldTheKernel) {
    std::mt19937 rng(4);
    std::uniform_real_distribution<float> u(0.f, 1.f);
    using V = csk::Vec3<double>;
    auto const dv = [](Vec3f a) { return V{double(a.x), double(a.y), double(a.z)}; };
    // True if x is in the box of obb(): within [-1, 1] along each column of m (Cramer's rule).
    auto const in_obb = [&](float const m[12], V x) {
        V const c[3] = {dv({m[0], m[4], m[8]}), dv({m[1], m[5], m[9]}), dv({m[2], m[6], m[10]})};
        x = x - dv({m[3], m[7], m[11]});
        for (int i = 0; i < 3; ++i) {
            V const n = cross(c[(i + 1) % 3], c[(i + 2) % 3]);
            if (std::abs(dot(n, x)) > std::abs(dot(n, c[i])))
                return false;
        }
        return true;
    };
    int cut_beams = 0, hits = 0, rims = 0, outside_aabb = 0, outside_obb = 0;
    for (int i = 0; i < 400; ++i) {
        // Every length in cut_pad has beams whose rounding it sets: the eye's, small beams near 0,
        // and without a footprint, |p0| or, from 0, s.
        float const size = i % 4 ? 1.f : 0.001f;
        csk::beam::PixelFootprint f;
        if (i % 4 < 2)
            f = {{0.5f, 0.5f, -2.f}, 0.001f, i % 8 < 4 ? 0.f : 0.001f};
        Vec3f const p0 = Vec3f{u(rng), u(rng), u(rng)} * (i % 4 == 3 ? 0.f : size);
        Header const b{p0,
                       p0 + (Vec3f{u(rng), u(rng), u(rng)} - Vec3f(0.5f)) * size,
                       (0.001f + 0.004f * u(rng)) * size,
                       0,
                       0,
                       i % 2 ? 0.f : 0.02f * u(rng)};
        std::vector<csk::beam::Piece> pieces;
        csk::detail::cut(b, f, 16.f, 0, [&](csk::beam::Piece const& p) { pieces.push_back(p); });
        cut_beams += pieces.size() > 1;
        float const len = length(b.p1 - b.p0);
        Vec3f const v = (b.p1 - b.p0) / len;
        csk::Frame const fr(v);
        for (csk::beam::Piece const& p : pieces) {
            auto const box = csk::detail::bounds(b, f, p, csk::detail::cut_pad(b, f, p));
            float m[12];
            ASSERT_TRUE(csk::detail::obb(b, f, p, csk::detail::cut_pad(b, f, p), m));
            float const a = std::max(p.s0, 0.f), e = std::min(p.s1, len);
            for (int j = 0; j <= 64; ++j) {
                float const s = a + (e - a) * float(j) / 64.f;
                Vec3f const x = b.p0 + v * s;
                float const w = csk::beam::width(b, f, x, s);
                for (int c = 0; c < 3; ++c) {
                    double const reach = double(w) * std::sqrt(1.0 - double(v[c]) * double(v[c]));
                    ASSERT_LE(double(box.lo[c]), double(x[c]) - reach) << i;
                    ASSERT_GE(double(box.hi[c]), double(x[c]) + reach) << i;
                }
                for (int k = 0; k < 16; ++k) {
                    double const phi = csk::pi<double> * k / 8.0;
                    V const rim = dv(fr.t) * std::cos(phi) + dv(fr.b) * std::sin(phi);
                    ASSERT_TRUE(in_obb(m, dv(x) + rim * double(w))) << i;
                }
            }
            // The ends of the piece. s1 belongs to the next piece, so the last s is just below it.
            for (float const s : {a, std::nextafter(e, 0.f)}) {
                Vec3f const x = b.p0 + v * s;
                float const w = csk::beam::width(b, f, x, s);
                auto const unpadded = csk::detail::bounds(b, f, p, 0.f);
                float m0[12];
                csk::detail::obb(b, f, p, 0.f, m0);
                for (int c = 0; c < 6; ++c) {
                    Vec3f dir(0.f); // across the beam, the unit vector furthest along axis c / 2
                    dir[c / 2] = c % 2 ? -1.f : 1.f;
                    dir = dir - v * dot(dir, v);
                    if (!(length(dir) > 1e-3f))
                        continue;
                    dir = normalize(dir);
                    for (int nudge = 0; nudge <= 4; ++nudge) {
                        csk::Query q;
                        q.x = x + dir * w;
                        for (int k = 0; k < 3; ++k)
                            for (int t = 0; t < nudge; ++t)
                                q.x[k] = std::nextafter(q.x[k], dir[k] < 0.f ? -kInf : kInf);
                        csk::beam::PointHit h;
                        if (!csk::beam::hit(b, q, h, f, &p))
                            continue;
                        for (int k = 0; k < 3; ++k) {
                            ASSERT_LE(box.lo[k], q.x[k]) << i;
                            ASSERT_GE(box.hi[k], q.x[k]) << i;
                            outside_aabb += !(unpadded.lo[k] <= q.x[k] && q.x[k] <= unpadded.hi[k]);
                        }
                        ASSERT_TRUE(in_obb(m, dv(q.x))) << i;
                        outside_obb += !in_obb(m0, dv(q.x));
                        ++rims;
                    }
                }
            }
        }
        // The point of a ray at tc, down to beam::hit's least angle, sin_theta = 0.0032, in a piece
        // cut at the hit. A window can start or end at tc, so the box must hold this very point.
        for (int j = 0; j < 256; ++j) {
            float const s = len * u(rng);
            Vec3f const x = b.p0 + v * s;
            float const w = csk::beam::width(b, f, x, s);
            float const sin = std::pow(10.f, -2.45f * u(rng)), phi = 2.f * csk::pi<float> * u(rng);
            csk::beam::Query q;
            q.dir = normalize(fr.to_world(
                {sin * std::cos(phi), sin * std::sin(phi), std::sqrt(1.f - sin * sin)}));
            q.origin = x + (Vec3f{u(rng), u(rng), u(rng)} - Vec3f(0.5f)) * w -
                       q.dir * (u(rng) * (length(p0) + s + w + length(f.eye) - length(x)));
            q.u_width = u(rng);
            csk::beam::Hit h;
            if (!csk::beam::hit(b, q, h, f))
                continue;
            for (csk::beam::Piece const& p :
                 {csk::beam::Piece{0, h.s, h.s + 16.f * w},
                  csk::beam::Piece{0, h.s - 16.f * w, std::nextafter(h.s, kInf)}}) {
                ASSERT_TRUE(csk::beam::hit(b, q, h, f, &p)) << i;
                V const at = dv(q.origin) + dv(q.dir) * double(h.tc);
                float const pad = csk::detail::cut_pad(b, f, p);
                auto const box = csk::detail::bounds(b, f, p, pad),
                           unpadded = csk::detail::bounds(b, f, p, 0.f);
                for (int c = 0; c < 3; ++c) {
                    ASSERT_LE(double(box.lo[c]), at[c]) << i << ' ' << h.sin_theta;
                    ASSERT_GE(double(box.hi[c]), at[c]) << i << ' ' << h.sin_theta;
                    outside_aabb +=
                        at[c] < double(unpadded.lo[c]) || double(unpadded.hi[c]) < at[c];
                }
                float m[12], m0[12];
                csk::detail::obb(b, f, p, pad, m);
                csk::detail::obb(b, f, p, 0.f, m0);
                ASSERT_TRUE(in_obb(m, at)) << i << ' ' << h.sin_theta;
                outside_obb += !in_obb(m0, at);
            }
            ++hits;
        }
    }
    EXPECT_GT(cut_beams, 250);
    EXPECT_GT(hits, 5000);
    EXPECT_GT(rims, 3000);
    EXPECT_GT(outside_aabb, 0);
    EXPECT_GT(outside_obb, 100);
}

// valid_beam refuses a non-finite end. A store drops such beams, but a device build may hold one.
TEST(PhotonBeams, AnEndNotFiniteIsRefused) {
    float const nan = std::numeric_limits<float>::quiet_NaN();
    Header const good{{-1.f, 0.f, 1.f}, {1.f, 0.f, 1.f}, 0.1f};
    EXPECT_TRUE(csk::detail::valid_beam(good, {}));
    EXPECT_FALSE(csk::detail::valid_beam({good.p0, {nan, 0.f, 1.f}, 0.1f}, {}));
    EXPECT_FALSE(csk::detail::valid_beam({{nan, 0.f, 1.f}, good.p1, 0.1f}, {}));
}

#else

namespace {

// The query medium: isotropic, albedo 1, culled at half density.
csk::HgMedium const kMedium{Vec3f(0.5f), Vec3f(0.5f), 0.0f, 0.25f};

// Random beams as photon paths leave them: the 1 to 4 beams of a photon share its time, and a
// quarter of the photons are static (h = 1).
struct Beams {
    std::vector<Header> h;
    std::vector<csk::PhotonTime> t;
};

Beams random_beams(uint32_t photons, float len, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(0.f, 1.f);
    Beams b;
    for (uint32_t p = 0; p < photons; ++p) {
        csk::PhotonTime const t{u(rng), u(rng) < 0.25f ? 1.f : 0.5f};
        Vec3f x{u(rng), u(rng), u(rng)};
        for (int c = 1 + int(4.f * u(rng)); c > 0; --c) {
            Vec3f const y = x + normalize(Vec3f{u(rng), u(rng), u(rng)} - Vec3f(0.5f)) * len;
            b.h.push_back({x, y, 0.005f + 0.03f * u(rng) * u(rng)});
            b.t.push_back(t);
            x = y;
        }
    }
    return b;
}

struct Errors {
    std::atomic<int> n{0};
    std::atomic<int> last{CSK_ERROR_NONE};
};

void on_error(void* u, CSKError code, CSKSeverity, char const*) {
    auto& e = *static_cast<Errors*>(u);
    e.n++;
    e.last = code;
}

// A host memory monitor that keeps a running total of the library's bytes.
bool count_bytes(void* u, int64_t bytes, bool) {
    *static_cast<std::atomic<int64_t>*>(u) += bytes;
    return true;
}

bool count_rtc_bytes(void* u, ssize_t bytes, bool) {
    *static_cast<std::atomic<int64_t>*>(u) += bytes;
    return true;
}

// True if generation g is larger than `last`, which becomes g. The step may exceed 1: other
// objects draw from the same counter.
testing::AssertionResult newer(uint32_t g, uint32_t& last) {
    uint32_t const was = std::exchange(last, g);
    if (g > was)
        return testing::AssertionSuccess();
    return testing::AssertionFailure() << "generation " << g << " after " << was;
}

csk::BeamMapDesc on(RTCDevice rtc) {
    csk::BeamMapDesc bd;
    bd.rtc_device = rtc;
    return bd;
}

} // namespace

// -------------------------------------------------------------------------- gathers

// [Jar11 eq. 38] for one beam crossed at right angles mid-length.
TEST(PhotonBeams, BeamBeam1DMatchesAnalytic) {
    csk::Device d{csk::DeviceDesc()};
    csk::BeamMap m(d);
    ASSERT_TRUE(m.build(fill(d, {{{-1.f, 0.f, 0.f}, {1.f, 0.f, 0.f}, 0.1f}})));
    auto const q = query({0.f, -2.f, 0.f}, {0.f, 1.f, 0.f}, 4.f);
    auto const v = m.view<RgbBeam>();
    float L = 0.f;
    ASSERT_TRUE(m.gather(q, [&](uint32_t i, csk::beam::Hit const& h, float kt) {
        L += kMedium(v[i], h, q).x * kt;
    }));

    // f K Tr_beam Tr_resid: tc = 2 and s = 1, w_r = w.
    float const want = 0.5f / (4.f * csk::pi<float>) / (2.f * 0.1f) * std::exp(-0.5f * 1.f) *
                       std::exp(-0.25f * 2.f);
    EXPECT_NEAR(L, want, 1e-6f);
}

TEST(PhotonBeams, ParallelAndMissedBeamsAddNothing) {
    csk::Device d{csk::DeviceDesc()};
    csk::BeamMap m(d);
    ASSERT_TRUE(m.build(fill(d, {{{-1.f, 0.f, 0.f}, {1.f, 0.f, 0.f}, 0.1f}})));
    EXPECT_TRUE(gather(m, query({-2.f, -0.05f, 0.f}, {1.f, 0.f, 0.f}, 4.f)).empty());
    EXPECT_TRUE(gather(m, query({0.f, -2.f, 1.f}, {0.f, 1.f, 0.f}, 4.f)).empty());
}

// Without a pixel width in the query, the minimum width [CK20 6.2.1] is the map's footprint at
// the hit (0.02 at 2 from the eye, or everywhere), else the beam's own width.
TEST(PhotonBeams, UnknownPixelWidthIsTheFootprintAtTheHit) {
    Header const b{{-1.f, 0.f, 0.f}, {1.f, 0.f, 0.f}, 0.1f};
    csk::beam::Query q;
    q.dir = {0.f, 1.f, 0.f};
    q.t_far = 4.f;
    csk::beam::Hit h;
    auto const hits = [&](float z, csk::beam::PixelFootprint const& f) {
        q.origin = {0.f, -2.f, z};
        return csk::beam::hit(b, q, h, f);
    };
    for (csk::beam::PixelFootprint const f :
         {csk::beam::PixelFootprint{{0.f, -2.f, 0.f}, 0.01f}, {{}, 0.f, 0.02f}}) {
        EXPECT_TRUE(hits(0.019f, f));
        EXPECT_FALSE(hits(0.021f, f));
    }
    EXPECT_TRUE(hits(0.099f, {}));
    EXPECT_FALSE(hits(0.101f, {}));
}

// A NaN u_width makes the width NaN, which hits nothing and is no error.
TEST(PhotonBeams, NanWidthVisitsNothing) {
    csk::Device d{csk::DeviceDesc()};
    csk::BeamMap m(d);
    Header const b{{-1.f, 0.f, 0.f}, {1.f, 0.f, 0.f}, 0.1f};
    ASSERT_TRUE(m.build(fill(d, {b})));
    auto q = query({0.f, -2.f, 0.f}, {0.f, 1.f, 0.f}, 4.f);
    EXPECT_EQ(gather(m, q).size(), 1u);
    q.u_width = std::numeric_limits<float>::quiet_NaN();
    EXPECT_TRUE(gather(m, q).empty());
    EXPECT_EQ(d.error(), CSK_ERROR_NONE);
    csk::beam::Hit h;
    EXPECT_FALSE(csk::beam::hit(b, q, h));
}

TEST(PhotonBeams, GatherMatchesBruteForce) {
    gather_matches_brute_force(csk::Device{csk::DeviceDesc()});
}

TEST(PhotonBeams, GatherMatchesBruteForceOnAxes) {
    gather_matches_brute_force_on_axes(csk::Device{csk::DeviceDesc()});
}

TEST(PhotonBeams, GatherMatchesBruteForceOnTies) {
    gather_matches_brute_force_on_ties(csk::Device{csk::DeviceDesc()});
}

TEST(PhotonBeams, PointGatherMatchesBruteForce) {
    point_gather_matches_brute_force(csk::Device{csk::DeviceDesc()});
}

TEST(PhotonBeams, PointGatherMatchesBruteForceOnTies) {
    point_gather_matches_brute_force_on_ties(csk::Device{csk::DeviceDesc()});
}

// The point kernel [Jar11 eq. 24] integrates to 1 over the plane across a beam, for k and for
// the other kernels of csk::kernel, at the beam's width and at a clipped radius.
TEST(PhotonBeams, PointKernelIntegratesToOneAcrossTheBeam) {
    csk::Device d{csk::DeviceDesc()};
    csk::BeamMap m(d);
    Header const b{{0.1f, 0.2f, 0.3f}, {0.9f, 0.6f, 0.7f}, 0.05f, 0, 0, 0.1f};
    ASSERT_TRUE(m.build(fill(d, {b})));
    Vec3f const v = normalize(b.p1 - b.p0);
    csk::Frame const fr(v);
    float const s = 0.5f;
    Vec3f const a = b.p0 + v * s;
    for (float const clip : {0.f, 0.03f}) {
        float const r = clip > 0.f ? clip : b.radius + b.cone_slope * s;
        int const n = 300;
        float const h = 2.4f * r / float(n);
        double sum[3] = {};
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) {
                csk::Query q;
                q.x = a + fr.t * (h * (float(i) + 0.5f) - 1.2f * r) +
                      fr.b * (h * (float(j) + 0.5f) - 1.2f * r);
                q.r = clip;
                auto const hits = gather(m, q);
                if (hits.empty())
                    continue;
                ASSERT_EQ(hits.size(), 1u);
                CSKBeamPointHit const& p = hits[0].h;
                EXPECT_NEAR(p.s, s, 1e-5f);
                EXPECT_NEAR(p.r, r, 1e-6f);
                EXPECT_EQ(p.k, csk::kernel(csk::Kernel::Uniform, 1.f, p.d2, p.r));
                double const area = double(h) * double(h);
                sum[0] += double(p.k) * area;
                sum[1] += double(csk::kernel(csk::Kernel::Cone, 1.f, p.d2, p.r)) * area;
                sum[2] += double(csk::kernel(csk::Kernel::Biweight, 1.f, p.d2, p.r)) * area;
            }
        for (double const x : sum)
            EXPECT_NEAR(x, 1.0, 5e-3) << "clip " << clip;
    }
}

TEST(Beams, PointGatherRefusesNullArguments) {
    csk::Device d{csk::DeviceDesc()};
    csk::BeamMap m(d);
    CSKPointQuery const q{{0.f, 0.f, 0.f}, -1.f, 0.f};
    auto const visit = [](void*, uint32_t, CSKBeamPointHit const*, float) {};
    EXPECT_FALSE(cskBeamMapGatherPoint(m.get(), nullptr, visit, nullptr));
    EXPECT_EQ(d.error(), CSK_ERROR_INVALID_ARGUMENT);
    EXPECT_FALSE(cskBeamMapGatherPoint(m.get(), &q, nullptr, nullptr));
    EXPECT_EQ(d.error(), CSK_ERROR_INVALID_ARGUMENT);
    EXPECT_FALSE(cskBeamMapGatherPoint(nullptr, &q, visit, nullptr));
    EXPECT_TRUE(cskBeamMapGatherPoint(m.get(), &q, visit, nullptr)); // empty
}

#if defined(__x86_64__) || defined(_M_X64)
// Ray and point gathers match brute force when the caller has FTZ and DAZ set. A query with the
// largest direction allowed is accepted and meets no beam.
TEST(PhotonBeams, GatherMatchesBruteForceInFtz) {
    Beams const b = random_beams(2000, 0.1f, 12);
    csk::Device d{csk::DeviceDesc()};
    csk::BeamMap m(d);
    ASSERT_TRUE(m.build(fill(d, b.h)));
    struct Csr {
        unsigned const saved = _mm_getcsr();
        ~Csr() { _mm_setcsr(saved); }
    } const csr;
    _mm_setcsr(csr.saved | 0x8040u); // FTZ | DAZ
    std::mt19937 rng(12);
    std::uniform_real_distribution<float> u(0.f, 1.f);
    std::size_t visits = 0, point_visits = 0;
    for (int k = 0; k < 500; ++k) {
        Vec3f const o{u(rng), u(rng), -1.f};
        auto q = query(o, normalize(Vec3f{u(rng), u(rng), 1.5f} - o), 3.f);
        if (k % 10 == 0)
            q.dir = Vec3f(k % 20 ? 1.844e18f : -1.844e18f);
        auto const v = gather(m, q);
        expect_same(v, brute_force(m.view<RgbBeam>(), q));
        visits += v.size();
        Header const& near = b.h[std::size_t(u(rng) * float(b.h.size() - 1))];
        float const along = u(rng);
        Vec3f const off{u(rng), u(rng), u(rng)};
        csk::Query p;
        p.x = near.p0 + (near.p1 - near.p0) * along + (off - Vec3f(0.5f)) * 0.04f;
        auto const pv = gather(m, p);
        expect_same(pv, brute_force(m.view<RgbBeam>(), p));
        point_visits += pv.size();
    }
    EXPECT_GT(visits, 300u);
    EXPECT_GT(point_visits, 200u);
}
#endif

// Gathers from many threads at once see what one thread sees.
TEST(Beams, ConcurrentGathers) {
    Beams const b = random_beams(2000, 0.1f, 8);
    csk::Device d{csk::DeviceDesc()};
    csk::BeamMap m(d);
    ASSERT_TRUE(m.build(fill(d, b.h, &b.t)));
    std::vector<csk::beam::Query> qs;
    std::mt19937 rng(8);
    std::uniform_real_distribution<float> u(0.f, 1.f);
    for (int k = 0; k < 400; ++k) {
        qs.push_back(query(Vec3f{u(rng), u(rng), -1.f}, Vec3f{0.f, 0.f, 1.f}, 3.f));
        qs.back().time = u(rng);
    }
    std::vector<std::vector<Visit>> want;
    std::size_t visits = 0;
    for (auto const& q : qs) {
        want.push_back(gather(m, q));
        visits += want.back().size();
    }
    EXPECT_GT(visits, 1000u);
    std::vector<std::thread> ts;
    for (int t = 0; t < 8; ++t)
        ts.emplace_back([&] {
            for (std::size_t k = 0; k < qs.size(); ++k)
                expect_same(gather(m, qs[k]), want[k]);
        });
    for (auto& t : ts)
        t.join();
}

// A query is a ray segment in [0, inf], as in Embree. A negative or NaN end is refused, as is an
// origin or direction that is NaN or outside Embree's range (1.844e18). An infinite t_far is
// accepted.
TEST(Beams, GatherTakesEmbreeRaySegments) {
    Beams const b = random_beams(2000, 0.1f, 10);
    csk::Device d{csk::DeviceDesc()};
    csk::BeamMap m(d);
    ASSERT_TRUE(m.build(fill(d, b.h)));
    auto q = query({0.5f, 0.5f, 0.5f}, {0.f, 0.f, 1.f}, kInf);
    auto const v = gather(m, q);
    EXPECT_FALSE(v.empty());
    expect_same(v, brute_force(m.view<RgbBeam>(), q));

    int visits = 0;
    auto const refused = [&](csk::beam::Query const& r) {
        EXPECT_FALSE(m.gather(r, [&](uint32_t, csk::beam::Hit const&, float) { ++visits; }));
        EXPECT_EQ(d.error(), CSK_ERROR_INVALID_ARGUMENT);
    };
    float const nan = std::numeric_limits<float>::quiet_NaN();
    q.t_far = 2.f;
    for (float const t : {-1.f, nan}) {
        auto r = q;
        r.t_near = t;
        refused(r);
        r = q;
        r.t_far = t;
        refused(r);
    }
    for (float const x : {nan, kInf, -2e18f})
        for (int c = 0; c < 6; ++c) {
            auto r = q;
            (c < 3 ? r.origin : r.dir)[c % 3] = x;
            refused(r);
        }
    EXPECT_EQ(visits, 0);
}

// An exception from visit ends the gather, which fails with the exception's message.
TEST(Beams, ThrowingVisitFailsTheGather) {
    std::vector<Header> hs;
    for (int i = 0; i < 10; ++i)
        hs.push_back({{-1.f, 0.f, 0.1f * float(i)}, {1.f, 0.f, 0.1f * float(i)}, 0.02f});
    csk::Device d{csk::DeviceDesc()};
    csk::BeamMap m(d);
    ASSERT_TRUE(m.build(fill(d, hs)));
    auto const q = query({0.f, 0.f, -1.f}, {0.f, 0.f, 1.f}, 3.f);
    ASSERT_EQ(gather(m, q).size(), hs.size());
    int seen = 0;
    EXPECT_FALSE(m.gather(q, [&](uint32_t, csk::beam::Hit const&, float) {
        if (++seen == 3)
            throw std::runtime_error("visit failed");
    }));
    EXPECT_EQ(seen, 3);
    std::string message;
    EXPECT_EQ(d.error(&message), CSK_ERROR_UNKNOWN);
    EXPECT_EQ(message, "visit failed");
    EXPECT_EQ(gather(m, q).size(), hs.size());
}

// All 16 host bits of a beam reach the view, at the index a gather reports. The build zeroes
// csk_reserved.
TEST(Beams, HostBitsReachTheViewAndTheGather) {
    Beams b = random_beams(2000, 0.1f, 14);
    for (std::size_t i = 0; i < b.h.size(); ++i) {
        b.h[i].host_bits = static_cast<uint16_t>(0xFFFFu - i);
        b.h[i].csk_reserved = static_cast<uint16_t>(i + 1);
    }
    csk::Device d{csk::DeviceDesc()};
    csk::BeamMap m(d);
    ASSERT_TRUE(m.build(fill(d, b.h, &b.t, 7)));
    auto const v = m.view<RgbBeam>();
    ASSERT_EQ(v.n, b.h.size());
    for (Header& h : b.h)
        h.csk_reserved = 0;
    EXPECT_EQ(std::memcmp(v.headers, b.h.data(), b.h.size() * sizeof(Header)), 0);
    int visits = 0, same = 0;
    EXPECT_TRUE(m.gather(query({0.5f, 0.5f, -1.f}, {0.f, 0.f, 1.f}, 3.f),
                         [&](uint32_t i, csk::beam::Hit const&, float) {
                             ++visits;
                             same += v.headers[i].host_bits == b.h[i].host_bits;
                         }));
    EXPECT_GT(visits, 0);
    EXPECT_EQ(same, visits);
}

// ------------------------------------------------------------------------- geometry

// beam::hit against the closest approach of the two lines in double, away from the thresholds.
TEST(Beams, HitIsTheClosestApproach) {
    std::mt19937 rng(3);
    std::uniform_real_distribution<float> u(0.f, 1.f);
    int hits = 0;
    for (int k = 0; k < 20000; ++k) {
        Header const b{{u(rng), u(rng), u(rng)}, {u(rng), u(rng), u(rng)}, 0.2f * u(rng)};
        Vec3f const dir = normalize(Vec3f{u(rng), u(rng), u(rng)} - Vec3f(0.5f));
        auto q = query(Vec3f{u(rng), u(rng), u(rng)} - dir, dir, 3.f * u(rng));
        q.t_near = 0.5f * u(rng);
        q.u_width = u(rng);

        using V = csk::Vec3<double>;
        auto const dv = [](Vec3f a) { return V{double(a.x), double(a.y), double(a.z)}; };
        V const o = dv(q.origin), w = dv(q.dir), p0 = dv(b.p0);
        double const len = length(dv(b.p1) - p0);
        V const e = (dv(b.p1) - p0) / len;
        double const uv = dot(w, e), a = dot(w, o - p0), bb = dot(e, o - p0);
        double const sin2 = 1.0 - uv * uv;
        double const s = (bb - uv * a) / sin2, tc = (uv * bb - a) / sin2;
        double const dist = length(o + w * tc - (p0 + e * s));
        double const t0 = double(q.t_near), t1 = double(q.t_far), r = double(b.radius);
        double const wp = std::min(0.01, r);
        double const wr = wp + (r - wp) * std::sqrt(double(q.u_width));
        double const margin = 1e-3;
        if (sin2 < 1e-2 || std::abs(s) < margin || std::abs(s - len) < margin ||
            std::abs(tc - t0) < margin || std::abs(tc - t1) < margin ||
            std::abs(dist - wr) < margin || wr < 1e-3)
            continue;
        bool const want = s > 0 && s < len && tc > t0 && tc < t1 && dist < wr;

        csk::beam::Hit h{};
        ASSERT_EQ(csk::beam::hit(b, q, h), want) << k;
        if (!want)
            continue;
        ++hits;
        EXPECT_NEAR(h.s, s, 1e-4);
        EXPECT_NEAR(h.tc, tc, 1e-4);
        EXPECT_NEAR(h.d_cam, tc - t0, 1e-4);
        EXPECT_NEAR(h.sin_theta, std::sqrt(sin2), 1e-4);
        EXPECT_NEAR(h.k, 1.0 / (2.0 * wr), 1e-4 / wr);
        EXPECT_NEAR(h.dir.x, e.x, 1e-6);
        EXPECT_NEAR(h.dir.y, e.y, 1e-6);
        EXPECT_NEAR(h.dir.z, e.z, 1e-6);
    }
    EXPECT_GT(hits, 100);
}

// ---------------------------------------------------------------------- times

// A timed build keeps the host's times bit for bit, in block order, on the library's threads and
// on host dispatchers that run tasks in any order (CSKDispatchFunction).
TEST(Beams, TimesAreTheHosts) {
    Beams const b = random_beams(2000, 0.02f, 5);
    int narrow = 0;
    for (csk::PhotonTime const& t : b.t)
        narrow += t.h < 1.f;
    ASSERT_GT(narrow, 1000);
    CSKDispatchFunction const dispatch[] = {nullptr, nullptr, csktest::threads_dispatch,
                                            csktest::reverse_dispatch, csktest::shuffle_dispatch};
    for (int config = 0; config < 5; ++config) {
        csk::DeviceDesc dd;
        dd.threads = config == 1 ? 1 : 0;
        dd.dispatch = dispatch[config];
        csk::Device d(dd);
        csk::BeamMap m(d);
        ASSERT_TRUE(m.build(fill(d, b.h, &b.t, 7)));
        auto const v = m.view<RgbBeam>();
        ASSERT_EQ(v.n, b.t.size());
        EXPECT_EQ(std::memcmp(v.times, b.t.data(), v.n * sizeof(csk::PhotonTime)), 0)
            << "config " << config;
    }
}

// A timed pass whose every h is 1 is static: the map and its gathers equal those of the untimed
// pass bit for bit. A tenth of the times are on the shutter's ends.
TEST(Beams, StaticTimedIsUntimed) {
    Beams b = random_beams(2000, 0.1f, 16);
    for (std::size_t i = 0; i < b.t.size(); ++i)
        b.t[i] = {i < b.t.size() / 10 ? std::round(b.t[i].t) : b.t[i].t, 1.f};
    csk::Device d{csk::DeviceDesc()};
    csk::BeamMap timed(d), untimed(d);
    ASSERT_TRUE(timed.build(fill(d, b.h, &b.t)));
    ASSERT_TRUE(untimed.build(fill(d, b.h)));
    auto const s = timed.view<RgbBeam>(), u = untimed.view<RgbBeam>();
    ASSERT_EQ(s.n, u.n);
    ASSERT_EQ(std::memcmp(s.times, b.t.data(), u.n * sizeof(csk::PhotonTime)), 0);
    ASSERT_EQ(std::memcmp(s.headers, u.headers, u.n * sizeof(Header)), 0);
    std::mt19937 rng(17);
    std::uniform_real_distribution<float> u01(0.f, 1.f);
    std::size_t visits = 0;
    for (int j = 0; j < 40; ++j) {
        Vec3f const o{u01(rng), u01(rng), u01(rng)};
        auto q = query(o, normalize(Vec3f{u01(rng), u01(rng), u01(rng)} - Vec3f(0.5f)), kInf);
        for (float const time : {-1.f, 0.f, 0.3f, 1.f}) {
            q.time = time;
            auto const v = gather(timed, q);
            expect_same(v, gather(untimed, q));
            visits += v.size();
        }
    }
    EXPECT_GT(visits, 500u);
}

// ------------------------------------------------------------- failures and memory

TEST(Beams, FailedPassLeavesTheMapEmpty) {
    Errors errors;
    csk::DeviceDesc dd;
    dd.error = on_error;
    dd.error_user = &errors;
    csk::Device d(dd);
    csk::BeamMap m(d);
    Beams const b = random_beams(100, 0.05f, 1);
    ASSERT_TRUE(m.build(fill(d, b.h)));
    CSKBeamMapData data{};
    ASSERT_TRUE(cskBeamMapGetData(m.get(), &data));
    EXPECT_EQ(data.count, b.h.size());
    uint32_t generation = 0;
    EXPECT_TRUE(newer(data.generation, generation));
    EXPECT_EQ(data.record_bytes, sizeof(RgbBeam));
    EXPECT_EQ(data.times, nullptr);

    auto over = fill(d, b.h, nullptr, 1, 10);
    EXPECT_TRUE(over.failed());
    EXPECT_EQ(d.error(), CSK_ERROR_CAPACITY); // from the append
    errors.n = 0;
    EXPECT_FALSE(m.build(over));
    EXPECT_EQ(errors.n.load(), 1);
    EXPECT_EQ(d.error(), CSK_ERROR_CAPACITY);
    ASSERT_TRUE(cskBeamMapGetData(m.get(), &data));
    EXPECT_EQ(data.count, 0u);
    EXPECT_EQ(data.headers, nullptr);
    EXPECT_TRUE(newer(data.generation, generation));
    EXPECT_TRUE(gather(m, query({0.5f, 0.5f, -1.f}, {0.f, 0.f, 1.f}, 3.f)).empty());

    // An empty pass builds an empty map.
    EXPECT_TRUE(m.build(csk::BeamDeposits<RgbBeam>(d)));
    ASSERT_TRUE(cskBeamMapGetData(m.get(), &data));
    EXPECT_EQ(data.count, 0u);
    EXPECT_TRUE(newer(data.generation, generation));
    over = {};
    m = {};
    EXPECT_EQ(d.stat("memory.bytes"), 0.0);
}

// A refused build leaves the map empty at a new generation and the pass untouched. Only the good
// builds count in the device's stats.
TEST(Beams, RefusedArgumentsLeaveTheMapEmpty) {
    csk::Device d{csk::DeviceDesc()}, other{csk::DeviceDesc()};
    EXPECT_EQ(d.stat("beam_map.beams"), 0.0);
    csk::BeamMap m(d);
    Beams const b = random_beams(100, 0.05f, 1);
    auto const foreign = fill(other, b.h);
    uint32_t generation = 0;
    auto const refused = [&](CSKBeamDeposits p) {
        ASSERT_TRUE(m.build(fill(d, b.h)));
        EXPECT_TRUE(newer(m.generation(), generation));
        EXPECT_FALSE(cskBeamMapBuild(m.get(), p));
        EXPECT_EQ(d.error(), CSK_ERROR_INVALID_ARGUMENT);
        CSKBeamMapData data{};
        ASSERT_TRUE(cskBeamMapGetData(m.get(), &data));
        EXPECT_EQ(data.count, 0u);
        EXPECT_EQ(data.headers, nullptr);
        EXPECT_EQ(data.record_bytes, 0u);
        EXPECT_TRUE(newer(data.generation, generation));
        EXPECT_TRUE(gather(m, query({0.5f, 0.5f, -1.f}, {0.f, 0.f, 1.f}, 3.f)).empty());
    };
    refused(nullptr);
    refused(foreign.get());
    auto const n = static_cast<int64_t>(b.h.size());
    EXPECT_EQ(foreign.count(), n);
    EXPECT_EQ(d.stat("beam_map.beams"), 2.0 * static_cast<double>(n));
    EXPECT_GE(d.stat("beam_map.build_seconds"), 0.0);
}

// Beams that Embree would drop from the BVH (a box with a NaN, an Inf or a value past 1.844e18)
// are refused, as are cone slopes that are negative or NaN.
TEST(Beams, BeamsOutsideEmbreesRangeAreRefused) {
    csk::Device d{csk::DeviceDesc()};
    csk::BeamMap m(d);
    Header const good{{-1.f, 0.f, 1.f}, {1.f, 0.f, 1.f}, 0.1f};
    std::vector<Header> const bad = {
        {good.p0, good.p1, kInf},
        {good.p0, good.p1, std::numeric_limits<float>::quiet_NaN()},
        {good.p0, good.p1, -0.1f},
        {good.p0, good.p1, 1e19f},
        {{1.8e18f, 0.f, 1.f}, good.p1, 1e17f},
        {good.p0, good.p1, 0.1f, 0, 0, -0.1f},
        {good.p0, good.p1, 0.1f, 0, 0, std::numeric_limits<float>::quiet_NaN()},
        {good.p0, {1e18f, 0.f, 1.f}, 0.1f, 0, 0, 1.f}};
    uint32_t generation = 0;
    for (Header const& h : bad) {
        EXPECT_FALSE(m.build(fill(d, {good, h})));
        EXPECT_EQ(d.error(), CSK_ERROR_INVALID_ARGUMENT);
        CSKBeamMapData data{};
        ASSERT_TRUE(cskBeamMapGetData(m.get(), &data));
        EXPECT_EQ(data.count, 0u);
        EXPECT_TRUE(newer(data.generation, generation));
    }
    // Inside the range, far out: built and gathered.
    ASSERT_TRUE(m.build(fill(d, {good, {{1.8e18f, 0.f, 1.f}, good.p1, 1e16f}})));
    auto const q = query({0.f, 0.f, 0.f}, {0.f, 0.f, 1.f}, 2.f);
    auto const v = gather(m, q);
    EXPECT_EQ(v.size(), 2u);
    expect_same(v, brute_force(m.view<RgbBeam>(), q));
}

// The BVH counts in the memory budget and the host's monitor. A budget that holds the pass but
// not the BVH refuses the build, which leaves the map empty and frees every byte.
TEST(Beams, BudgetRefusesTheBuild) {
    Beams const b = random_beams(2000, 0.05f, 2);
    uint32_t const blocks = 64; // one append per block
    double pass_bytes, built_bytes;
    {
        std::atomic<int64_t> host{0};
        csk::DeviceDesc dd;
        dd.memory = count_bytes;
        dd.memory_user = &host;
        csk::Device d(dd);
        auto pass = fill(d, b.h, nullptr, blocks);
        pass_bytes = d.stat("memory.bytes");
        csk::BeamMap m(d);
        ASSERT_TRUE(m.build(pass));
        built_bytes = d.stat("memory.bytes");
        EXPECT_EQ(double(host.load()), built_bytes);
        m = {};
        pass = {};
        EXPECT_EQ(host.load(), 0);
        EXPECT_EQ(d.stat("memory.bytes"), 0.0);
    }
    double const joined = double(b.h.size() * (sizeof(Header) + sizeof(RgbBeam)));
    double blocks_bytes = 0; // each block's segment is a multiple of 8 bytes (pass.cpp)
    std::size_t const per = (b.h.size() + blocks - 1) / blocks;
    for (std::size_t at = 0; at < b.h.size(); at += per) {
        std::size_t const m = std::min(per, b.h.size() - at);
        blocks_bytes += double((16 + m * (sizeof(Header) + sizeof(RgbBeam)) + 7) & ~std::size_t{7});
    }
    EXPECT_EQ(pass_bytes, blocks_bytes);
    ASSERT_GT(built_bytes, pass_bytes + joined); // the BVH outweighs the pass

    Errors errors;
    csk::DeviceDesc dd;
    dd.memory_budget = int64_t((pass_bytes + joined + built_bytes) / 2); // the join fits
    dd.error = on_error;
    dd.error_user = &errors;
    csk::Device d(dd);
    csk::BeamMap m(d);
    EXPECT_FALSE(m.build(fill(d, b.h, nullptr, blocks, int64_t(b.h.size()))));
    std::string message;
    EXPECT_EQ(d.error(&message), CSK_ERROR_OUT_OF_MEMORY);
    EXPECT_NE(message.find("memory budget"), std::string::npos) << message;
    EXPECT_EQ(errors.n.load(), 1);
    EXPECT_EQ(m.view<RgbBeam>().n, 0u);
    EXPECT_EQ(d.stat("memory.bytes"), 0.0);

    // What fits builds.
    Beams const few = random_beams(50, 0.05f, 3);
    EXPECT_TRUE(m.build(fill(d, few.h)));
    EXPECT_EQ(m.view<RgbBeam>().n, few.h.size());
}

// A timed build with its k-th reservation refused (and every later one when persistent) succeeds,
// or fails with CSK_ERROR_OUT_OF_MEMORY, the map empty and the pass taken. Embree may call the
// monitor from several threads at once, so the k-th reservation differs from run to run.
TEST(Beams, RefusalAnywhere) {
    Beams const b = random_beams(500, 0.05f, 7);
    for (bool const persistent : {false, true}) {
        SCOPED_TRACE(persistent ? "persistent" : "transient");
        csktest::Reservations res(persistent);
        csk::DeviceDesc dd;
        csk::Device const d(res.on(dd));
        csk::BeamMap m(d);
        int const sites = csktest::each_reservation_refusal(
            d.get(), res,
            [&] {
                auto const pass = fill(d, b.h, &b.t);
                bool const ok = m.build(pass);
                EXPECT_EQ(pass.count(), 0);
                return ok;
            },
            [&](bool ok) {
                EXPECT_EQ(m.size(), ok ? b.h.size() : 0u);
                m.clear();
            });
        EXPECT_GT(sites, 10);
        for (char const* site : {"beam pieces", "beam BVH"})
            EXPECT_TRUE(res.reached(site)) << site;
    }
}

// ------------------------------------------------------------------ host RTCDevice

// The map retains and uses a host's RTCDevice, whose memory monitor sees the BVH.
TEST(Beams, HostRtcDevice) {
    std::atomic<int64_t> rtc_bytes{0};
    RTCDevice rtc = rtcNewDevice(nullptr);
    rtcSetDeviceMemoryMonitorFunction(rtc, count_rtc_bytes, &rtc_bytes);
    csk::Device d{csk::DeviceDesc()};
    csk::BeamMap m(d, on(rtc));
    rtcReleaseDevice(rtc); // the map holds a reference

    Beams const b = random_beams(500, 0.05f, 4);
    ASSERT_TRUE(m.build(fill(d, b.h, &b.t)));
    EXPECT_GT(rtc_bytes.load(), 0);
    EXPECT_EQ(d.stat("memory.bytes"),
              double(b.h.size() * (sizeof(Header) + sizeof(RgbBeam) + sizeof(csk::PhotonTime))));
    auto const q = query({0.5f, 0.5f, -1.f}, {0.f, 0.f, 1.f}, 3.f);
    auto const v = gather(m, q);
    EXPECT_FALSE(v.empty());
    expect_same(v, brute_force(m.view<RgbBeam>(), q));

    m = {};
    EXPECT_EQ(rtc_bytes.load(), 0);
}

// A refusal by the host's monitor fails the build as the budget does.
TEST(Beams, HostRtcDeviceRefusal) {
    RTCDevice rtc = rtcNewDevice(nullptr);
    rtcSetDeviceMemoryMonitorFunction(
        rtc, [](void*, ssize_t bytes, bool) { return bytes <= 0; }, nullptr);
    csk::Device d{csk::DeviceDesc()};
    csk::BeamMap m(d, on(rtc));
    rtcReleaseDevice(rtc);
    Beams const b = random_beams(100, 0.05f, 6);
    EXPECT_FALSE(m.build(fill(d, b.h)));
    EXPECT_EQ(d.error(), CSK_ERROR_OUT_OF_MEMORY);
    EXPECT_EQ(m.view<RgbBeam>().n, 0u);
    EXPECT_EQ(d.stat("memory.bytes"), 0.0);
}

// The BVH commit runs as a library task. On a one-thread device (TBB) every Embree allocation
// comes from one thread. On a host dispatcher a build makes three dispatches: the cut's count,
// the cut's write, and the commit.
TEST(Beams, CommitIsALibraryTask) {
    Beams const b = random_beams(100000, 0.01f, 11);
#if CSK_TASKING_TBB
    struct Threads {
        std::mutex mutex;
        std::set<std::thread::id> ids;
    } seen;
    RTCDevice rtc = rtcNewDevice(nullptr);
    rtcSetDeviceMemoryMonitorFunction(
        rtc,
        [](void* u, ssize_t, bool) {
            auto& s = *static_cast<Threads*>(u);
            std::lock_guard<std::mutex> lock(s.mutex);
            s.ids.insert(std::this_thread::get_id());
            return true;
        },
        &seen);
    {
        csk::DeviceDesc dd;
        dd.threads = 1;
        csk::Device d(dd);
        csk::BeamMap m(d, on(rtc));
        ASSERT_TRUE(m.build(fill(d, b.h)));
        EXPECT_EQ(seen.ids.size(), 1u);
    }
    rtcReleaseDevice(rtc);
#endif

    std::atomic<int> dispatches{0};
    csk::DeviceDesc dd;
    dd.dispatch = [](void* u, uint32_t count, CSKTaskFunction task, void* task_user) {
        ++*static_cast<std::atomic<int>*>(u);
        csktest::threads_dispatch(nullptr, count, task, task_user);
    };
    dd.dispatch_user = &dispatches;
    csk::Device d(dd);
    csk::BeamMap m(d);
    ASSERT_TRUE(m.build(fill(d, b.h)));
    EXPECT_EQ(dispatches.load(), 3);
}

// With a dispatcher the BVH build runs on Embree's tasking. A host confines it through its own
// RTCDevice (CSKDeviceDesc.dispatch): "threads=1" keeps the build on the dispatching thread.
TEST(Beams, DispatcherHostConfinesTheBuildThroughItsDevice) {
    struct Threads {
        std::mutex mutex;
        std::set<std::thread::id> ids;
    } seen;
    RTCDevice rtc = rtcNewDevice("threads=1");
    rtcSetDeviceMemoryMonitorFunction(
        rtc,
        [](void* u, ssize_t, bool) {
            auto& s = *static_cast<Threads*>(u);
            std::lock_guard<std::mutex> lock(s.mutex);
            s.ids.insert(std::this_thread::get_id());
            return true;
        },
        &seen);
    {
        csk::DeviceDesc dd;
        dd.dispatch = csktest::serial_dispatch;
        csk::Device d(dd);
        csk::BeamMap m(d, on(rtc));
        ASSERT_TRUE(m.build(fill(d, random_beams(100000, 0.01f, 12).h)));
    }
    rtcReleaseDevice(rtc);
    EXPECT_EQ(seen.ids, std::set<std::thread::id>{std::this_thread::get_id()});
}

#if CSK_TASKING_TBB
// Embree runs on the most threads any of its devices asks for, and the library's own device asks
// for all. So a host's "threads=2" holds only while every map uses the host's device
// (CSKBeamMapDesc.rtc_device).
TEST(Beams, HostEmbreeThreadCap) {
    auto const cap = [] {
        return tbb::global_control::active_value(tbb::global_control::max_allowed_parallelism);
    };
    std::size_t const all = cap();
    RTCDevice rtc = rtcNewDevice("threads=2");
    if (all <= 2 || rtcGetDeviceProperty(rtc, RTC_DEVICE_PROPERTY_TASKING_SYSTEM) != 1) {
        rtcReleaseDevice(rtc);
        GTEST_SKIP() << "needs more than 2 threads and Embree on TBB";
    }
    EXPECT_EQ(cap(), 2u);
    csk::Device d{csk::DeviceDesc()};
    {
        csk::BeamMap const hosts(d, on(rtc));
        EXPECT_EQ(cap(), 2u);
        csk::BeamMap const own(d);
        EXPECT_EQ(cap(), all);
    }
    EXPECT_EQ(cap(), 2u);
    rtcReleaseDevice(rtc);
    EXPECT_EQ(cap(), all);
}
#endif

// The wrapper's size and generation. Every build bumps the generation, also a failed one.
TEST(Beams, WrapperSizeAndGeneration) {
    csk::Device d{csk::DeviceDesc()};
    csk::BeamMap m(d);
    EXPECT_EQ(m.size(), 0u);
    EXPECT_EQ(m.generation(), 0u);
    uint32_t generation = 0;
    Beams const b = random_beams(100, 0.05f, 1);
    ASSERT_TRUE(m.build(fill(d, b.h)));
    EXPECT_EQ(m.size(), b.h.size());
    EXPECT_TRUE(newer(m.generation(), generation));
    EXPECT_FALSE(m.build(fill(d, b.h, nullptr, 1, 10)));
    EXPECT_EQ(m.size(), 0u);
    EXPECT_TRUE(newer(m.generation(), generation));
    EXPECT_TRUE(m.build(csk::BeamDeposits<RgbBeam>(d)));
    EXPECT_EQ(m.size(), 0u);
    EXPECT_TRUE(newer(m.generation(), generation));
}

// Clear (C and C++) empties a map at a new generation, also a new map, and frees its beams and
// BVH. A later build gathers as before. A null map is ignored.
TEST(Beams, ClearEmptiesTheMap) {
    csk::Device d{csk::DeviceDesc()};
    csk::BeamMap m(d);
    uint32_t generation = 0;
    m.clear();
    EXPECT_TRUE(newer(m.generation(), generation));
    EXPECT_EQ(m.size(), 0u);
    Beams const b = random_beams(500, 0.05f, 14);
    auto const q = query({0.5f, 0.5f, -1.f}, {0.f, 0.f, 1.f}, 3.f);
    ASSERT_TRUE(m.build(fill(d, b.h, &b.t)));
    EXPECT_TRUE(newer(m.generation(), generation));
    auto const hits = gather(m, q);
    ASSERT_FALSE(hits.empty());
    EXPECT_GT(d.stat("memory.bytes"), 0.0);

    cskBeamMapClear(m.get());
    EXPECT_TRUE(newer(m.generation(), generation));
    CSKBeamMapData data{};
    ASSERT_TRUE(cskBeamMapGetData(m.get(), &data));
    EXPECT_EQ(data.count, 0u);
    EXPECT_EQ(data.headers, nullptr);
    EXPECT_EQ(data.records, nullptr);
    EXPECT_EQ(data.times, nullptr);
    EXPECT_EQ(data.record_bytes, 0u);
    EXPECT_EQ(m.view<RgbBeam>().n, 0u);
    EXPECT_TRUE(gather(m, q).empty());
    EXPECT_EQ(d.stat("memory.bytes"), 0.0);
    ASSERT_TRUE(m.build(fill(d, b.h, &b.t)));
    expect_same(gather(m, q), hits);
    cskBeamMapClear(nullptr);
}

// A map rebuilt over passes that grow, shrink and empty, timed or not, at HIGH and LOW quality,
// equals a new map built from the same pass: the same beams bit for bit and the same gathers.
TEST(Beams, RebuildsAreNewMaps) {
    csk::Device d{csk::DeviceDesc()};
    std::mt19937 rng(21);
    std::uniform_real_distribution<float> u(0.f, 1.f);
    // The beams over 8 blocks, each with a distinct record.
    auto const pass = [&](Beams const& b, bool timed, std::size_t k) {
        csk::BeamDeposits<RgbBeam> p(d, {.timed = timed});
        std::size_t const per = (b.h.size() + 7) / 8;
        for (uint32_t blk = 0; blk < 8; ++blk) {
            auto block = p.block(blk);
            for (std::size_t i = blk * per; i < std::min(b.h.size(), (blk + 1) * per); ++i) {
                RgbBeam r = record();
                r.flux = Vec3f(float(i), float(k), 1.f);
                block.push(b.h[i], r, timed ? b.t[i] : csk::PhotonTime{});
            }
        }
        return p;
    };
    for (CSKBuildQuality const quality : {CSK_BUILD_QUALITY_HIGH, CSK_BUILD_QUALITY_LOW}) {
        csk::BeamMapDesc bd;
        bd.build_quality = quality;
        csk::BeamMap m(d, bd);
        uint32_t generation = 0;
        uint32_t const photons[] = {300, 3000, 800, 0, 3000, 1, 1500};
        for (std::size_t k = 0; k < std::size(photons); ++k) {
            bool const timed = k % 3;
            SCOPED_TRACE(testing::Message() << "quality " << quality << " photons " << photons[k]
                                            << " timed " << timed);
            Beams const b = random_beams(photons[k], 0.1f, static_cast<uint32_t>(k + 30));
            ASSERT_TRUE(m.build(pass(b, timed, k)));
            EXPECT_TRUE(newer(m.generation(), generation));
            csk::BeamMap fresh(d, bd);
            ASSERT_TRUE(fresh.build(pass(b, timed, k)));
            CSKBeamMapData x{}, y{};
            ASSERT_TRUE(cskBeamMapGetData(m.get(), &x));
            ASSERT_TRUE(cskBeamMapGetData(fresh.get(), &y));
            ASSERT_EQ(x.count, b.h.size());
            ASSERT_EQ(y.count, x.count);
            EXPECT_EQ(x.record_bytes, y.record_bytes);
            EXPECT_EQ((x.times == nullptr), !timed || x.count == 0);
            EXPECT_EQ((y.times == nullptr), (x.times == nullptr));
            if (x.count) {
                EXPECT_EQ(std::memcmp(x.headers, y.headers, x.count * sizeof(CSKBeamHeader)), 0);
                EXPECT_EQ(std::memcmp(x.records, y.records, std::size_t{x.count} * x.record_bytes),
                          0);
            }
            if (x.times) {
                EXPECT_EQ(std::memcmp(x.times, y.times, x.count * sizeof(CSKPhotonTime)), 0);
            }
            for (int q = 0; q < 200; ++q) {
                auto w =
                    query(Vec3f{u(rng), u(rng), -1.f}, normalize(Vec3f{u(rng), u(rng), 2.f}), 4.f);
                w.time = u(rng);
                expect_same(gather(m, w), gather(fresh, w));
            }
        }
    }
}

// A map keeps its beam storage and its BVH blocks between builds, so a build of as many beams
// or fewer reserves no more. Clear frees them. The host's RTCDevice has one thread, so its
// builds take the blocks in the same order.
TEST(Beams, RebuildsReuseTheMapsMemory) {
    std::atomic<int64_t> rtc_bytes{0};
    RTCDevice rtc = rtcNewDevice("threads=1");
    rtcSetDeviceMemoryMonitorFunction(rtc, count_rtc_bytes, &rtc_bytes);
    csk::Device d{csk::DeviceDesc()};
    csk::BeamMap m(d, on(rtc));
    rtcReleaseDevice(rtc);
    Beams const b = random_beams(3000, 0.1f, 40);
    ASSERT_TRUE(m.build(fill(d, b.h, &b.t)));
    csk::BeamMapView<RgbBeam> const first = m.view<RgbBeam>();
    double const beams = d.stat("memory.bytes");
    EXPECT_EQ(beams,
              double(b.h.size() * (sizeof(Header) + sizeof(RgbBeam) + sizeof(csk::PhotonTime))));
    int64_t bvh = rtc_bytes.load();
    for (std::size_t n : {b.h.size(), b.h.size() / 3, std::size_t{0}, b.h.size()}) {
        SCOPED_TRACE(testing::Message() << n << " beams");
        std::vector<Header> const h(b.h.begin(), b.h.begin() + std::ptrdiff_t(n));
        std::vector<csk::PhotonTime> const t(b.t.begin(), b.t.begin() + std::ptrdiff_t(n));
        ASSERT_TRUE(m.build(fill(d, h, &t)));
        EXPECT_EQ(d.stat("memory.bytes"), beams);
        EXPECT_LE(rtc_bytes.load(), bvh);
        bvh = rtc_bytes.load();
        if (n) {
            csk::BeamMapView<RgbBeam> const v = m.view<RgbBeam>();
            EXPECT_EQ(v.headers, first.headers);
            EXPECT_EQ(v.records, first.records);
            EXPECT_EQ(v.times, first.times);
        }
    }

    // After a small build, the BVH of a larger build is as large as that of a new map.
    std::vector<Header> const few(b.h.begin(), b.h.begin() + 20);
    m.clear();
    ASSERT_TRUE(m.build(fill(d, few)));
    ASSERT_TRUE(m.build(fill(d, b.h, &b.t)));
    int64_t const reused = rtc_bytes.load();
    m.clear();
    EXPECT_EQ(d.stat("memory.bytes"), 0.0);
    ASSERT_TRUE(m.build(fill(d, b.h, &b.t)));
    EXPECT_EQ(reused, rtc_bytes.load());
    m = {};
    EXPECT_EQ(rtc_bytes.load(), 0);
}

// The wrapper's desc reaches Embree: LOW and HIGH quality use different amounts of memory, and
// every map gathers as brute force does, timed or not.
TEST(Beams, WrapperTakesTheDesc) {
    Beams const b = random_beams(20000, 0.01f, 13);
    auto const q = query({0.5f, 0.5f, -1.f}, {0.f, 0.f, 1.f}, 3.f);
    auto const bytes = [&](CSKBuildQuality quality, bool timed) {
        csk::Device d{csk::DeviceDesc()};
        csk::BeamMapDesc bd;
        bd.build_quality = quality;
        csk::BeamMap m(d, bd);
        EXPECT_TRUE(m.build(fill(d, b.h, timed ? &b.t : nullptr)));
        auto const v = gather(m, q);
        EXPECT_FALSE(v.empty());
        expect_same(v, brute_force(m.view<RgbBeam>(), q));
        return d.stat("memory.bytes");
    };
    EXPECT_NE(bytes(CSK_BUILD_QUALITY_LOW, false), bytes(CSK_BUILD_QUALITY_HIGH, false));
    bytes(CSK_BUILD_QUALITY_MEDIUM, true);
    bytes(CSK_BUILD_QUALITY_LOW, true);
}

TEST(Beams, DescIsValidated) {
    csk::Device d{csk::DeviceDesc()};
    CSKBeamMapDesc bd;
    cskBeamMapDescInit(&bd);
    bd.build_quality = static_cast<CSKBuildQuality>(RTC_BUILD_QUALITY_REFIT);
    EXPECT_EQ(cskNewBeamMap(d.get(), &bd), nullptr);
    EXPECT_EQ(d.error(), CSK_ERROR_INVALID_ARGUMENT);
    bd.build_quality = CSK_BUILD_QUALITY_HIGH;
    // The footprint needs a finite eye, angle and width, the last two >= 0.
    for (int k = 0; k < 4; ++k) {
        CSKBeamMapDesc f = bd;
        if (k == 0)
            f.pixel_footprint.angle = -1.f;
        else if (k == 1)
            f.pixel_footprint.angle = std::numeric_limits<float>::infinity();
        else if (k == 2)
            f.pixel_footprint.width = -1.f;
        else
            f.pixel_footprint.eye[2] = std::numeric_limits<float>::quiet_NaN();
        EXPECT_EQ(cskNewBeamMap(d.get(), &f), nullptr) << k;
        EXPECT_EQ(d.error(), CSK_ERROR_INVALID_ARGUMENT);
    }
}

#endif // CSK_TEST_INTERNAL
