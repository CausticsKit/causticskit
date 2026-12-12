// Photon beams: the geometry against the closest approach, gathers against brute force, time
// widths on any threads, the failure contract and the budget, and a host RTCDevice.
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

// csk_tests, or with CSK_TEST_INTERNAL csk_beams_tests, which reaches the device and runs
// the gather's checks on the object csk_tests' device does not pick (isa.h).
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

// A test beam: unit flux, sigma_t 0.5, a delta light's pdf.
RgbBeam record() {
    RgbBeam r;
    r.flux = Vec3f(1.f);
    r.sigma_t = Vec3f(0.5f);
    r.light_pdf = kInf;
    return r;
}

// A window of a ray, u_width 1 making the width the beam's own.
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

// Pushes beams over `blocks` blocks of the pass.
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

// Every whole beam beam::hit finds, in index order: what a gather over the pieces must visit.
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

// Traversal visits every beam the window meets once, with beam::hit's values: what brute
// force over all of them gives, untimed under a pixel footprint and timed (each with its time
// kernel). Half the beams widen along them, so a beam's pieces differ in length.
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
    fd.pixel_footprint = {{0.5f, 0.5f, -2.f}, 0.004f}; // 0.008-0.016 over the cube
    csk::BeamMap untimed(d, fd), timed(d);
    double const pieces = d.stat("beam_map.pieces"), beams = d.stat("beam_map.beams");
    ASSERT_TRUE(untimed.build(fill(d, all), kInf));
    ASSERT_TRUE(timed.build(fill(d, all, &times), kInf));
    EXPECT_GT(d.stat("beam_map.pieces") - pieces, d.stat("beam_map.beams") - beams); // cut
    std::size_t visits = 0, timed_visits = 0;
    for (int k = 0; k < 1000; ++k) {
        auto q = query(point() * 3.f - Vec3f(1.f), normalize(point() - Vec3f(0.5f)), 3.f);
        q.u_width = u(rng);
        q.t_near = 0.5f * u(rng);
        // unknown twice (the footprint at the hit; w on the timed map, which has none),
        // among the radii, past them all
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

// The walk's own cases against brute force: a ray along an axis, one in a face of a beam's
// box, one of no direction (its origin alone, at t = 0) and one with no end, over beams of
// which a third lie along an axis and forty are one beam, more than a leaf holds.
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
    ASSERT_TRUE(m.build(fill(d, all), kInf));
    std::size_t visits[4] = {};
    for (int k = 0; k < 2000; ++k) {
        Header const& b = all[std::size_t(u(rng) * 899.f)];
        // from within b's radius of its p0
        auto q = query(b.p0 + (point() - Vec3f(0.5f)) * b.radius, axis(), 3.f);
        switch (k % 4) {
        case 0:
            q.origin = q.origin - q.dir;
            q.u_width = u(rng);
            break;
        case 1: { // on an axis across the ray's
            int const c = q.dir.x != 0.f ? 1 : 0;
            auto const box = csk::beam::bounds(b);
            q.origin = q.origin - q.dir;
            q.origin[c] = (u(rng) < 0.5f ? box.lo : box.hi)[c];
            break;
        }
        case 2:
            q.origin = q.origin + (b.p1 - b.p0) * u(rng);
            q.dir = Vec3f(0.f);
            break;
        default: // through the pile, across it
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

// beam::hit's ties, on values a float holds exactly: a beam's ends and a window's are in
// (s = 0, s = its length, tc = t_near, tc = t_far), the kernel's edge is out (the distance
// is wr) and the least length a beam may have is in, each flipped by an ulp.
void gather_matches_brute_force_on_ties(csk::Device const& d) {
    csk::BeamMap m(d);
    float const least = 1e-9f; // sqrt(x * x) is x: the beam at y = 0.5 has this length
    ASSERT_TRUE(
        m.build(fill(d, {{{0.25f, 0.5f, 0.5f}, {0.75f, 0.5f, 0.5f}, 0.125f},
                         {{0.f, 0.5f, 0.5f}, {least, 0.5f, 0.5f}, 0.125f},
                         {{0.f, 1.5f, 0.5f}, {std::nextafter(least, 0.f), 1.5f, 0.5f}, 0.125f}}),
                kInf));
    // Up past the beam at (x, y): s = x - 0.25, tc = 0.5, distance |y - 0.5|, wr = 0.125.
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

} // namespace

#if CSK_TEST_INTERNAL

// The library's own object where a device of this CPU picks a variant: what a CPU below
// x86-64-v3 runs. A library compiled for AVX itself has the one object for both.
TEST(PhotonBeams, OwnObjectMatchesBruteForce) {
    csk::Device d{csk::DeviceDesc()};
    if (d.get()->isa_level < 3)
        GTEST_SKIP() << "the device picks the library's own object, which csk_tests ran";
    d.get()->isa_level = 0;
    gather_matches_brute_force(d);
    gather_matches_brute_force_on_axes(d);
    gather_matches_brute_force_on_ties(d);
}

// The cut (beam_cut.h), on values a float holds exactly: pieces k of their start's widths
// long, the first from -inf and the last to +inf, so each s of the beam is in one; a width that
// does not move the cut ends it, as do kMaxPieces.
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
    Header longer = along; // any rest is a piece
    longer.p1.x = 1.f + 0x1p-20f;
    EXPECT_EQ(ends(longer, {}), (S{-inf, 0.25f, 0.5f, 0.75f, 1.f, inf}));
    Header cone = along;
    cone.cone_slope = 1.f / 16.f; // 16 widths from s: 0.25 + 2 s
    EXPECT_EQ(ends(cone, {}), (S{-inf, 0.25f, 0.75f, inf}));
    Header const far{{1.f, 0.f, 0.f}, {3.f, 0.f, 0.f}, 0.f};
    csk::beam::PixelFootprint const origin{{0.f, 0.f, 0.f}, 1.f / 64.f}; // (1 + s) / 4
    EXPECT_EQ(ends(far, origin), (S{-inf, 0.25f, 0.5625f, 0.953125f, 1.44140625f, inf}));
    EXPECT_EQ(ends({{0.f, 0.f, 0.f}, {1.f, 0.f, 0.f}, 0.f}, {}), (S{-inf, inf}));
    auto const capped = cut({{0.f, 0.f, 0.f}, {100.f, 0.f, 0.f}, 1e-6f}, {});
    EXPECT_EQ(capped.size(), csk::detail::kMaxPieces);
    EXPECT_EQ(capped.back().s1, inf);
}

// A cut beam's piece boxes hold the kernel over their parts of it at the points beam::hit
// tests, cone slopes and a footprint widening it. A beam of one piece has beam::bounds.
TEST(PhotonBeams, PieceBoxesHoldTheKernel) {
    std::mt19937 rng(4);
    std::uniform_real_distribution<float> u(0.f, 1.f);
    csk::beam::PixelFootprint const f{{0.5f, 0.5f, -2.f}, 0.004f};
    int cut_beams = 0;
    for (int i = 0; i < 300; ++i) {
        Vec3f const p0{u(rng), u(rng), u(rng)};
        Header const b{p0,
                       p0 + Vec3f{u(rng), u(rng), u(rng)} - Vec3f(0.5f),
                       0.001f + 0.004f * u(rng),
                       0,
                       0,
                       i % 2 ? 0.f : 0.02f * u(rng)};
        std::vector<csk::beam::Piece> pieces;
        csk::detail::cut(b, f, 16.f, 0, [&](csk::beam::Piece const& p) { pieces.push_back(p); });
        if (pieces.size() < 2)
            continue;
        ++cut_beams;
        float const len = length(b.p1 - b.p0);
        Vec3f const v = (b.p1 - b.p0) / len;
        for (csk::beam::Piece const& p : pieces) {
            auto const box = csk::detail::bounds(b, f, p, csk::detail::cut_pad(b, f));
            float const a = std::max(p.s0, 0.f), e = std::min(p.s1, len);
            for (int j = 0; j <= 64; ++j) {
                float const s = a + (e - a) * float(j) / 64.f;
                Vec3f const x = b.p0 + v * s;
                float const w = csk::beam::width(b, f, x, s);
                for (int c = 0; c < 3; ++c) {
                    ASSERT_LE(box.lo[c], x[c] - w) << i;
                    ASSERT_GE(box.hi[c], x[c] + w) << i;
                }
            }
        }
    }
    EXPECT_GT(cut_beams, 250);
}

#else

namespace {

// The query medium: isotropic, albedo 1, culled at half density.
csk::HgMedium const kMedium{Vec3f(0.5f), Vec3f(0.5f), 0.0f, 0.25f};

// Beams in the unit cube as photons leave them: a photon's chunks share its time, and a
// quarter of the photons met nothing that moves (h = 1).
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

// A host's memory monitor: its running total of the library's bytes.
bool count_bytes(void* u, int64_t bytes, bool) {
    *static_cast<std::atomic<int64_t>*>(u) += bytes;
    return true;
}

bool count_rtc_bytes(void* u, ssize_t bytes, bool) {
    *static_cast<std::atomic<int64_t>*>(u) += bytes;
    return true;
}

// Every build takes a larger generation than the map's last, by any step (other objects
// take theirs from the same counter); `last` becomes g.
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

// Jarosz et al. 2011 eq. 38 for one beam crossed at right angles mid-length.
TEST(PhotonBeams, BeamBeam1DMatchesAnalytic) {
    csk::Device d{csk::DeviceDesc()};
    csk::BeamMap m(d);
    ASSERT_TRUE(m.build(fill(d, {{{-1.f, 0.f, 0.f}, {1.f, 0.f, 0.f}, 0.1f}}), kInf));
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
    ASSERT_TRUE(m.build(fill(d, {{{-1.f, 0.f, 0.f}, {1.f, 0.f, 0.f}, 0.1f}}), kInf));
    EXPECT_TRUE(gather(m, query({-2.f, -0.05f, 0.f}, {1.f, 0.f, 0.f}, 4.f)).empty());
    EXPECT_TRUE(gather(m, query({0.f, -2.f, 1.f}, {0.f, 1.f, 0.f}, 4.f)).empty());
}

// CK20 6.2.1's pixel minimum, where the query gives none: the footprint at the hit (2 from
// the eye: 0.02), else w.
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
    csk::beam::PixelFootprint const f{{0.f, -2.f, 0.f}, 0.01f};
    EXPECT_TRUE(hits(0.019f, f));
    EXPECT_FALSE(hits(0.021f, f));
    EXPECT_TRUE(hits(0.099f, {}));
    EXPECT_FALSE(hits(0.101f, {}));
}

// A NaN u_width makes wr NaN, which counts as no width (non-finite values become 0).
TEST(PhotonBeams, NanWidthVisitsNothing) {
    csk::Device d{csk::DeviceDesc()};
    csk::BeamMap m(d);
    Header const b{{-1.f, 0.f, 0.f}, {1.f, 0.f, 0.f}, 0.1f};
    ASSERT_TRUE(m.build(fill(d, {b}), kInf));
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

#if defined(__x86_64__) || defined(_M_X64)
// A gather in its caller's FTZ and DAZ is brute force's there. Along the largest direction a query
// may have it is taken and meets no beam, as brute force.
TEST(PhotonBeams, GatherMatchesBruteForceInFtz) {
    Beams const b = random_beams(2000, 0.1f, 12);
    csk::Device d{csk::DeviceDesc()};
    csk::BeamMap m(d);
    ASSERT_TRUE(m.build(fill(d, b.h), kInf));
    struct Csr {
        unsigned const saved = _mm_getcsr();
        ~Csr() { _mm_setcsr(saved); }
    } const csr;
    _mm_setcsr(csr.saved | 0x8040u); // FTZ | DAZ
    std::mt19937 rng(12);
    std::uniform_real_distribution<float> u(0.f, 1.f);
    std::size_t visits = 0;
    for (int k = 0; k < 500; ++k) {
        Vec3f const o{u(rng), u(rng), -1.f};
        auto q = query(o, normalize(Vec3f{u(rng), u(rng), 1.5f} - o), 3.f);
        if (k % 10 == 0)
            q.dir = Vec3f(k % 20 ? 1.844e18f : -1.844e18f);
        auto const v = gather(m, q);
        expect_same(v, brute_force(m.view<RgbBeam>(), q));
        visits += v.size();
    }
    EXPECT_GT(visits, 300u);
}
#endif

// Gathers from many threads at once see what one thread sees.
TEST(Beams, ConcurrentGathers) {
    Beams const b = random_beams(2000, 0.1f, 8);
    csk::Device d{csk::DeviceDesc()};
    csk::BeamMap m(d);
    ASSERT_TRUE(m.build(fill(d, b.h, &b.t), kInf));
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

// A window is a ray segment in [0, inf], as Embree's and OptiX's: one starting behind the
// origin or with a NaN end is refused, as is an origin or direction that is NaN or past
// Embree's range (1.844e18; from six times it beam::hit's dot of the two overflows, and
// further out the walk's slab test makes NaNs). A window reaching infinity matches brute force.
TEST(Beams, GatherTakesEmbreeRaySegments) {
    Beams const b = random_beams(2000, 0.1f, 10);
    csk::Device d{csk::DeviceDesc()};
    csk::BeamMap m(d);
    ASSERT_TRUE(m.build(fill(d, b.h), kInf));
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

// What visit throws ends the gather, which fails with it rather than returning a part.
TEST(Beams, ThrowingVisitFailsTheGather) {
    std::vector<Header> hs;
    for (int i = 0; i < 10; ++i)
        hs.push_back({{-1.f, 0.f, 0.1f * float(i)}, {1.f, 0.f, 0.1f * float(i)}, 0.02f});
    csk::Device d{csk::DeviceDesc()};
    csk::BeamMap m(d);
    ASSERT_TRUE(m.build(fill(d, hs), kInf));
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

// A beam's host bits, all 16 of them, reach the view beside the rest of its header, in the
// order its blocks join, where a gather's index finds them; csk_reserved is the build's 0
// whatever the host left there.
TEST(Beams, HostBitsReachTheViewAndTheGather) {
    Beams b = random_beams(2000, 0.1f, 14);
    for (std::size_t i = 0; i < b.h.size(); ++i) {
        b.h[i].host_bits = static_cast<uint16_t>(0xFFFFu - i);
        b.h[i].csk_reserved = static_cast<uint16_t>(i + 1);
    }
    csk::Device d{csk::DeviceDesc()};
    csk::BeamMap m(d);
    ASSERT_TRUE(m.build(fill(d, b.h, &b.t, 7), 0.1f));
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

// beam::hit's closest approach against the lines' in double, away from its thresholds.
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

// ---------------------------------------------------------------------- time widths

// Time widths, bit for bit alike, with M past 2 Np (the cube root of the timed count) and
// isolated beams that see too few, on the library's arena at any width and on host dispatchers,
// in any order (causticskit.h, CSKDispatchFunction). TimeWidthsAreBruteForce checks their values.
TEST(Beams, TimeWidthsAreTheSameOnAnyThreads) {
    Beams b = random_beams(24000, 0.02f, 5);
    for (int i = 0; i < 200; ++i) {
        b.h.push_back({{10.f + float(i), 0.f, 0.f}, {10.5f + float(i), 0.f, 0.f}, 0.01f});
        b.t.push_back({0.5f, 0.5f});
    }
    float const max_radius = 0.08f;
    uint32_t n_timed = 0;
    for (csk::PhotonTime const& t : b.t)
        n_timed += t.h < 1.f;
    ASSERT_GT(std::cbrt(double(n_timed)), 2.0 * csk::BeamMapDesc().np + 1.0);

    std::vector<csk::PhotonTime> want;
    CSKDispatchFunction const dispatch[] = {nullptr, nullptr, csktest::threads_dispatch,
                                            csktest::reverse_dispatch, csktest::shuffle_dispatch};
    for (int config = 0; config < 5; ++config) {
        csk::DeviceDesc dd;
        dd.threads = config == 1 ? 1 : 0;
        dd.dispatch = dispatch[config];
        csk::Device d(dd);
        csk::BeamMap m(d);
        ASSERT_TRUE(m.build(fill(d, b.h, &b.t, 7), max_radius));
        auto const v = m.view<RgbBeam>();
        ASSERT_EQ(v.n, b.t.size());
        ASSERT_NE(v.times, nullptr);
        if (config == 0)
            want.assign(v.times, v.times + v.n);
        EXPECT_EQ(std::memcmp(v.times, want.data(), want.size() * sizeof(csk::PhotonTime)), 0)
            << "config " << config;
    }
    int narrowed = 0, too_few = 0;
    for (std::size_t i = 0; i < want.size(); ++i) {
        narrowed += want[i].h < 1.f;
        too_few += b.t[i].h < 1.f && want[i].h == 1.f;
    }
    EXPECT_GT(narrowed, 10000);
    EXPECT_GE(too_few, 200);
}

// Time widths against their rule by sorting: a timed beam's photon's images and those of the M
// nearest timed beams of other photons, by segment distance from its midpoint within max_radius,
// M = max(2 Np, cbrt(timed)); the Np + 1 nearest in time set h, 1 where fewer than Np are found.
TEST(Beams, TimeWidthsAreBruteForce) {
    uint32_t const np = csk::BeamMapDesc().np;
    int narrowed = 0, too_few = 0, ties = 0;
    for (uint32_t const photons : {2000u, 24000u})
        for (float const max_radius : {kInf, 0.03f}) {
            SCOPED_TRACE(testing::Message() << photons << " photons, radius " << max_radius);
            Beams const b = random_beams(photons, 0.02f, 9);
            csk::Device d{csk::DeviceDesc()};
            csk::BeamMap m(d);
            ASSERT_TRUE(m.build(fill(d, b.h, &b.t), max_radius));
            auto const v = m.view<RgbBeam>();
            ASSERT_EQ(v.n, b.h.size());
            auto const timed = [&](std::size_t j) { return b.t[j].h < 1.f; };
            std::size_t n_timed = 0;
            for (std::size_t j = 0; j < v.n; ++j)
                n_timed += timed(j);
            std::size_t const M =
                std::max<std::size_t>(2 * np, static_cast<std::size_t>(std::cbrt(double(n_timed))));
            for (std::size_t i = 0; i < v.n; i += v.n / 400 + 1) {
                ASSERT_EQ(v.times[i].t, b.t[i].t);
                if (!timed(i)) {
                    EXPECT_EQ(v.times[i].h, 1.f) << i;
                    continue;
                }
                using V = csk::Vec3<double>;
                auto const dv = [](Vec3f a) { return V{double(a.x), double(a.y), double(a.z)}; };
                V const at = (dv(b.h[i].p0) + dv(b.h[i].p1)) * 0.5;
                std::vector<std::pair<double, float>> nb; // d2, t
                for (std::size_t j = 0; j < v.n; ++j) {
                    if (!timed(j) || b.t[j].t == b.t[i].t)
                        continue;
                    V const p0 = dv(b.h[j].p0), e = dv(b.h[j].p1) - p0;
                    double const s = std::clamp(dot(at - p0, e) / dot(e, e), 0.0, 1.0);
                    double const d2 = length_squared(p0 + e * s - at);
                    if (d2 < double(max_radius) * double(max_radius))
                        nb.push_back({d2, b.t[j].t});
                }
                std::size_t const kept = std::min(nb.size(), M + 1);
                std::partial_sort(nb.begin(), nb.begin() + std::ptrdiff_t(kept), nb.end());
                // The M-th and the next within float rounding at different times: either may
                // be found.
                if (kept > M && nb[M].second != nb[M - 1].second &&
                    nb[M].first - nb[M - 1].first < 1e-5 * nb[M].first) {
                    ++ties;
                    continue;
                }
                nb.resize(std::min(nb.size(), M));
                if (nb.size() < np) {
                    EXPECT_EQ(v.times[i].h, 1.f) << i;
                    ++too_few;
                    continue;
                }
                float const ti = b.t[i].t;
                std::vector<float> dt{0.f, 2.f * ti, 2.f - 2.f * ti};
                for (auto const& [d2, t] : nb)
                    for (float const x : {std::abs(t - ti), t + ti, 2.f - t - ti})
                        dt.push_back(x);
                std::sort(dt.begin(), dt.end());
                EXPECT_EQ(v.times[i].h, std::min(dt[np], 1.f)) << i;
                narrowed += v.times[i].h < 1.f;
            }
        }
    EXPECT_GT(narrowed, 400);
    EXPECT_GT(too_few, 100);
    EXPECT_LT(ties, 20);
}

// A timed pass whose every h is 1 is static: its map and gathers are the untimed pass's bits. As in
// PhotonMap.StaticTimedIsUntimed, a tenth sit on the shutter's ends.
TEST(Beams, StaticTimedIsUntimed) {
    Beams b = random_beams(2000, 0.1f, 16);
    for (std::size_t i = 0; i < b.t.size(); ++i)
        b.t[i] = {i < b.t.size() / 10 ? std::round(b.t[i].t) : b.t[i].t, 1.f};
    csk::Device d{csk::DeviceDesc()};
    csk::BeamMap timed(d), untimed(d);
    ASSERT_TRUE(timed.build(fill(d, b.h, &b.t), kInf));
    ASSERT_TRUE(untimed.build(fill(d, b.h), kInf));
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
    ASSERT_TRUE(m.build(fill(d, b.h), kInf));
    CSKBeamMapData data{};
    ASSERT_TRUE(cskBeamMapGetData(m.get(), &data));
    EXPECT_EQ(data.count, b.h.size());
    uint32_t generation = 0;
    EXPECT_TRUE(newer(data.generation, generation));
    EXPECT_EQ(data.record_bytes, sizeof(RgbBeam));
    EXPECT_EQ(data.times, nullptr);

    auto over = fill(d, b.h, nullptr, 1, 10);
    EXPECT_TRUE(over.failed());
    EXPECT_EQ(d.error(), CSK_ERROR_CAPACITY); // the append's
    errors.n = 0;
    EXPECT_FALSE(m.build(over, kInf));
    EXPECT_EQ(errors.n.load(), 1);
    EXPECT_EQ(d.error(), CSK_ERROR_CAPACITY);
    ASSERT_TRUE(cskBeamMapGetData(m.get(), &data));
    EXPECT_EQ(data.count, 0u);
    EXPECT_EQ(data.headers, nullptr);
    EXPECT_TRUE(newer(data.generation, generation));
    EXPECT_TRUE(gather(m, query({0.5f, 0.5f, -1.f}, {0.f, 0.f, 1.f}, 3.f)).empty());

    // An empty pass builds an empty map.
    EXPECT_TRUE(m.build(csk::BeamDeposits<RgbBeam>(d), kInf));
    ASSERT_TRUE(cskBeamMapGetData(m.get(), &data));
    EXPECT_EQ(data.count, 0u);
    EXPECT_TRUE(newer(data.generation, generation));
    over = {};
    m = {};
    EXPECT_EQ(d.stat("memory.bytes"), 0.0);
}

// A refused build after a good one leaves the map empty with its generation bumped, as a
// failed one does, and the pass as it was; the good ones count in the device's stats.
TEST(Beams, RefusedArgumentsLeaveTheMapEmpty) {
    csk::Device d{csk::DeviceDesc()}, other{csk::DeviceDesc()};
    EXPECT_EQ(d.stat("beam_map.beams"), 0.0);
    csk::BeamMap m(d);
    Beams const b = random_beams(100, 0.05f, 1);
    auto const pass = fill(d, b.h), foreign = fill(other, b.h);
    uint32_t generation = 0;
    auto const refused = [&](CSKBeamDeposits p, float max_radius) {
        ASSERT_TRUE(m.build(fill(d, b.h), kInf));
        EXPECT_TRUE(newer(m.generation(), generation));
        EXPECT_FALSE(cskBeamMapBuild(m.get(), p, max_radius));
        EXPECT_EQ(d.error(), CSK_ERROR_INVALID_ARGUMENT);
        CSKBeamMapData data{};
        ASSERT_TRUE(cskBeamMapGetData(m.get(), &data));
        EXPECT_EQ(data.count, 0u);
        EXPECT_EQ(data.headers, nullptr);
        EXPECT_EQ(data.record_bytes, 0u);
        EXPECT_TRUE(newer(data.generation, generation));
        EXPECT_TRUE(gather(m, query({0.5f, 0.5f, -1.f}, {0.f, 0.f, 1.f}, 3.f)).empty());
    };
    refused(pass.get(), 0.0f);
    refused(pass.get(), -1.0f);
    refused(pass.get(), std::numeric_limits<float>::quiet_NaN());
    refused(nullptr, kInf);
    refused(foreign.get(), kInf);
    auto const n = static_cast<int64_t>(b.h.size());
    EXPECT_EQ(pass.count(), n);
    EXPECT_EQ(foreign.count(), n);
    EXPECT_EQ(d.stat("beam_map.beams"), 5.0 * static_cast<double>(n));
    EXPECT_GE(d.stat("beam_map.build_seconds"), 0.0);
}

// Beams Embree would leave out of the BVH (a box with a NaN, an Inf or a value past
// 1.844e18) are refused, so no gather or time width silently misses one, as are cone slopes
// < 0 or NaN.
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
        EXPECT_FALSE(m.build(fill(d, {good, h}), kInf));
        EXPECT_EQ(d.error(), CSK_ERROR_INVALID_ARGUMENT);
        CSKBeamMapData data{};
        ASSERT_TRUE(cskBeamMapGetData(m.get(), &data));
        EXPECT_EQ(data.count, 0u);
        EXPECT_TRUE(newer(data.generation, generation));
    }
    // Inside the range, far out: built and gathered.
    ASSERT_TRUE(m.build(fill(d, {good, {{1.8e18f, 0.f, 1.f}, good.p1, 1e16f}}), kInf));
    auto const q = query({0.f, 0.f, 0.f}, {0.f, 0.f, 1.f}, 2.f);
    auto const v = gather(m, q);
    EXPECT_EQ(v.size(), 2u);
    expect_same(v, brute_force(m.view<RgbBeam>(), q));
}

// The BVH is in the budget and the host's monitor: a budget that holds the pass but not the
// BVH refuses the build, which leaves the map empty and every byte returned.
TEST(Beams, BudgetRefusesTheBuild) {
    Beams const b = random_beams(2000, 0.05f, 2);
    uint32_t const blocks = 64; // an append each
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
        ASSERT_TRUE(m.build(pass, kInf));
        built_bytes = d.stat("memory.bytes");
        EXPECT_EQ(double(host.load()), built_bytes);
        m = {};
        pass = {};
        EXPECT_EQ(host.load(), 0);
        EXPECT_EQ(d.stat("memory.bytes"), 0.0);
    }
    double const joined = double(b.h.size() * (sizeof(Header) + sizeof(RgbBeam)));
    double blocks_bytes = 0; // a block's segment, a multiple of 8 B (pass.cpp)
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
    EXPECT_FALSE(m.build(fill(d, b.h, nullptr, blocks, int64_t(b.h.size())), kInf));
    std::string message;
    EXPECT_EQ(d.error(&message), CSK_ERROR_OUT_OF_MEMORY);
    EXPECT_NE(message.find("memory budget"), std::string::npos) << message;
    EXPECT_EQ(errors.n.load(), 1);
    EXPECT_EQ(m.view<RgbBeam>().n, 0u);
    EXPECT_EQ(d.stat("memory.bytes"), 0.0);

    // What fits builds.
    Beams const few = random_beams(50, 0.05f, 3);
    EXPECT_TRUE(m.build(fill(d, few.h), kInf));
    EXPECT_EQ(m.view<RgbBeam>().n, few.h.size());
}

// A timed build with its k-th reservation refused, and every later one when persistent: the
// time widths' (set_time_radii) and the BVH's, which reach the device's callback through the
// library's Embree device's monitor. Embree may call it from several threads at once
// (rtcSetDeviceMemoryMonitorFunction.md), so the k-th differs from run to run, as in Embree's
// own randomised sweep (verify.cpp:5417); every run's build succeeds, or fails with
// CSK_ERROR_OUT_OF_MEMORY, the map empty and the pass taken (cskBeamMapBuild).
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
                bool const ok = m.build(pass, 0.1f);
                EXPECT_EQ(pass.count(), 0);
                return ok;
            },
            [&](bool ok) {
                EXPECT_EQ(m.size(), ok ? b.h.size() : 0u);
                m.clear();
            });
        EXPECT_GT(sites, 10);
        for (char const* site : {"beam time flags", "beam time widths", "beam BVH"})
            EXPECT_TRUE(res.reached(site)) << site;
    }
}

// ------------------------------------------------------------------ host RTCDevice

// A host's device is retained and used, and its own monitor sees the BVH.
TEST(Beams, HostRtcDevice) {
    std::atomic<int64_t> rtc_bytes{0};
    RTCDevice rtc = rtcNewDevice(nullptr);
    rtcSetDeviceMemoryMonitorFunction(rtc, count_rtc_bytes, &rtc_bytes);
    csk::Device d{csk::DeviceDesc()};
    csk::BeamMap m(d, on(rtc));
    rtcReleaseDevice(rtc); // the map's reference keeps it

    Beams const b = random_beams(500, 0.05f, 4);
    ASSERT_TRUE(m.build(fill(d, b.h, &b.t), 0.1f));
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

// A host monitor's refusal fails the build as the budget's does.
TEST(Beams, HostRtcDeviceRefusal) {
    RTCDevice rtc = rtcNewDevice(nullptr);
    rtcSetDeviceMemoryMonitorFunction(
        rtc, [](void*, ssize_t bytes, bool) { return bytes <= 0; }, nullptr);
    csk::Device d{csk::DeviceDesc()};
    csk::BeamMap m(d, on(rtc));
    rtcReleaseDevice(rtc);
    Beams const b = random_beams(100, 0.05f, 6);
    EXPECT_FALSE(m.build(fill(d, b.h), kInf));
    EXPECT_EQ(d.error(), CSK_ERROR_OUT_OF_MEMORY);
    EXPECT_EQ(m.view<RgbBeam>().n, 0u);
    EXPECT_EQ(d.stat("memory.bytes"), 0.0);
}

// The BVH commit is a library task: on the default backend's device of one thread every
// Embree allocation comes from that thread, and on a host's dispatcher an untimed build
// dispatches the cut's count and write and the commit.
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
        ASSERT_TRUE(m.build(fill(d, b.h), kInf));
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
    ASSERT_TRUE(m.build(fill(d, b.h), kInf));
    EXPECT_EQ(dispatches.load(), 3);
}

// With a dispatcher the BVH build runs on Embree's tasking, which a host confines through
// its own device (CSKDeviceDesc.dispatch): "threads=1" keeps it on the dispatcher's thread.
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
        ASSERT_TRUE(m.build(fill(d, random_beams(100000, 0.01f, 12).h), kInf));
    }
    rtcReleaseDevice(rtc);
    EXPECT_EQ(seen.ids, std::set<std::thread::id>{std::this_thread::get_id()});
}

#if CSK_TASKING_TBB
// Embree runs on the most threads its devices ask for, and the library's own device asks for
// all: a host's "threads=2" lapses for the whole process while a map on that device lives,
// and holds with a map on the host's device (CSKBeamMapDesc.rtc_device).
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

// The wrapper's size and generation, which every build bumps, refused or failed too.
TEST(Beams, WrapperSizeAndGeneration) {
    csk::Device d{csk::DeviceDesc()};
    csk::BeamMap m(d);
    EXPECT_EQ(m.size(), 0u);
    EXPECT_EQ(m.generation(), 0u);
    uint32_t generation = 0;
    Beams const b = random_beams(100, 0.05f, 1);
    ASSERT_TRUE(m.build(fill(d, b.h), kInf));
    EXPECT_EQ(m.size(), b.h.size());
    EXPECT_TRUE(newer(m.generation(), generation));
    EXPECT_FALSE(m.build(fill(d, b.h), 0.0f));
    EXPECT_EQ(m.size(), 0u);
    EXPECT_TRUE(newer(m.generation(), generation));
    ASSERT_TRUE(m.build(fill(d, b.h), kInf));
    EXPECT_TRUE(newer(m.generation(), generation));
    EXPECT_FALSE(m.build(fill(d, b.h, nullptr, 1, 10), kInf));
    EXPECT_EQ(m.size(), 0u);
    EXPECT_TRUE(newer(m.generation(), generation));
    EXPECT_TRUE(m.build(csk::BeamDeposits<RgbBeam>(d), kInf));
    EXPECT_EQ(m.size(), 0u);
    EXPECT_TRUE(newer(m.generation(), generation));
}

// Clear (C and C++) empties a map with no pass or radius at a new generation, a new map's too,
// and frees its beams and BVH; a later build gathers as before. A null map is ignored.
TEST(Beams, ClearEmptiesTheMap) {
    csk::Device d{csk::DeviceDesc()};
    csk::BeamMap m(d);
    uint32_t generation = 0;
    m.clear();
    EXPECT_TRUE(newer(m.generation(), generation));
    EXPECT_EQ(m.size(), 0u);
    Beams const b = random_beams(500, 0.05f, 14);
    auto const q = query({0.5f, 0.5f, -1.f}, {0.f, 0.f, 1.f}, 3.f);
    ASSERT_TRUE(m.build(fill(d, b.h, &b.t), 0.1f));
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
    ASSERT_TRUE(m.build(fill(d, b.h, &b.t), 0.1f));
    expect_same(gather(m, q), hits);
    cskBeamMapClear(nullptr);
}

// The wrapper's desc reaches Embree: LOW's Morton tree keeps other bytes than HIGH's, and
// every map gathers as brute force does, a timed one whose scene was COMPACT too.
TEST(Beams, WrapperTakesTheDesc) {
    Beams const b = random_beams(20000, 0.01f, 13);
    auto const q = query({0.5f, 0.5f, -1.f}, {0.f, 0.f, 1.f}, 3.f);
    auto const bytes = [&](CSKBuildQuality quality, uint32_t flags, bool timed) {
        csk::Device d{csk::DeviceDesc()};
        csk::BeamMapDesc bd;
        bd.build_quality = quality;
        bd.rtc_scene_flags = flags;
        csk::BeamMap m(d, bd);
        EXPECT_TRUE(m.build(fill(d, b.h, timed ? &b.t : nullptr), kInf));
        auto const v = gather(m, q);
        EXPECT_FALSE(v.empty());
        expect_same(v, brute_force(m.view<RgbBeam>(), q));
        return d.stat("memory.bytes");
    };
    EXPECT_NE(bytes(CSK_BUILD_QUALITY_LOW, 0, false), bytes(CSK_BUILD_QUALITY_HIGH, 0, false));
    bytes(CSK_BUILD_QUALITY_MEDIUM, RTC_SCENE_FLAG_COMPACT, true);
    bytes(CSK_BUILD_QUALITY_LOW, RTC_SCENE_FLAG_COMPACT, true);
}

TEST(Beams, DescIsValidated) {
    csk::Device d{csk::DeviceDesc()};
    CSKBeamMapDesc bd;
    cskBeamMapDescInit(&bd);
    bd.np = 0;
    EXPECT_EQ(cskNewBeamMap(d.get(), &bd), nullptr);
    EXPECT_EQ(d.error(), CSK_ERROR_INVALID_ARGUMENT);
    bd.np = 1u << 30;
    EXPECT_EQ(cskNewBeamMap(d.get(), &bd), nullptr);
    EXPECT_EQ(d.error(), CSK_ERROR_INVALID_ARGUMENT);
    bd.np = 16;
    bd.build_quality = static_cast<CSKBuildQuality>(RTC_BUILD_QUALITY_REFIT);
    EXPECT_EQ(cskNewBeamMap(d.get(), &bd), nullptr);
    EXPECT_EQ(d.error(), CSK_ERROR_INVALID_ARGUMENT);
    bd.build_quality = CSK_BUILD_QUALITY_HIGH;
    for (int k = 0; k < 3; ++k) { // a finite eye and an angle >= 0
        CSKBeamMapDesc f = bd;
        if (k == 0)
            f.pixel_footprint.angle = -1.f;
        else if (k == 1)
            f.pixel_footprint.angle = std::numeric_limits<float>::infinity();
        else
            f.pixel_footprint.eye[2] = std::numeric_limits<float>::quiet_NaN();
        EXPECT_EQ(cskNewBeamMap(d.get(), &f), nullptr) << k;
        EXPECT_EQ(d.error(), CSK_ERROR_INVALID_ARGUMENT);
    }
}

#endif // CSK_TEST_INTERNAL
