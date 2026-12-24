// Synthetic photon data shared by the CPU benchmarks and the GPU benchmarks (gpu.cu).
#pragma once

#include <causticskit/causticskit.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <tuple>
#include <vector>

CSK_NAMESPACE_USE

namespace bench {

inline constexpr float kSceneRadius = 1.0f; // the cap on Knn radii: the scene's size
inline constexpr uint32_t kBlock = 4096;    // deposits pushed per host task
inline constexpr uint32_t kWidth = 1920, kHeight = 1080, kPixels = kWidth * kHeight;
inline constexpr uint32_t kFound = 16; // photons a lookup finds: Knn's default k

// A one-entry cache: the value made from `key`, reused while the key stays the same. Benchmarks
// are registered in key order, so each value is made once.
template <class V, class... K> std::shared_ptr<V const> last(K const&... key) {
    static std::mutex m;
    static std::shared_ptr<V const> v;
    static std::tuple<K...> k;
    std::scoped_lock const lock(m);
    if (!v || k != std::tuple<K...>(key...)) {
        v.reset();
        v = std::make_shared<V const>(key...);
        k = {key...};
    }
    return v;
}

// The photons' distribution: two thirds in a Gaussian focus of sigma 0.05 and a third uniform,
// on the unit square at z = 0 (a floor) or in the unit cube (a fog, its focus a shaft along z).
enum Dist { kFloor, kVolume };
inline constexpr char const* kDistName[] = {"floor", "volume"};

// A pass's deposits. A third of the paths meet nothing that moves (h = 1). A record's guide id
// is the deposit's index.
struct Deposits {
    std::vector<csk::Deposit> d;
    std::vector<csk::RgbPhoton> rec;
    std::vector<csk::PhotonTime> t;

    Deposits(Dist dist, uint32_t n, uint32_t seed = 1) : d(n), rec(n), t(n) {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> u(0.f, 1.f);
        std::normal_distribution<float> g(0.5f, 0.05f);
        for (uint32_t i = 0; i < n; ++i) {
            bool const focus = i % 3 != 0;
            float const x = focus ? g(rng) : u(rng), y = focus ? g(rng) : u(rng);
            d[i].pos = {x, y, dist == kVolume ? u(rng) : 0.f};
            rec[i].dir = {0.f, 0.f, 1.f};
            rec[i].flux = {0.5f + u(rng), 0.5f + u(rng), 0.5f + u(rng)};
            rec[i].guide = i;
            rec[i].light_pdf = u(rng);
            t[i] = {u(rng), focus ? 0.0f : 1.0f};
        }
    }
};

// Pushes block b, deposits [b * size, (b + 1) * size), as one host task would.
inline void push_block(csk::PhotonDeposits<csk::RgbPhoton> const& pass, Deposits const& in,
                       bool timed, uint32_t b, uint32_t size = kBlock) {
    auto const n = static_cast<uint32_t>(in.d.size());
    auto block = pass.block(b);
    for (uint32_t i = b * size; i < std::min(n, (b + 1) * size); ++i)
        block.push(in.d[i], in.rec[i], timed ? in.t[i] : csk::PhotonTime{});
}

inline void fill(csk::PhotonDeposits<csk::RgbPhoton> const& pass, Deposits const& in, bool timed) {
    for (uint32_t b = 0; b * kBlock < in.d.size(); ++b)
        push_block(pass, in, timed, b);
}

// The radius at which a pixel's lookup finds about k of n photons on average.
inline float fixed_radius(Dist dist, uint32_t n, uint32_t k) {
    double const share = k / (csk::pi<double> * n);
    return static_cast<float>(dist == kVolume ? std::cbrt(0.75 * share) : std::sqrt(share));
}

// Calls f(x, y) for the image's pixels in a renderer's order: tile by tile, by rows in a tile.
template <class F> void tiles(uint32_t width, uint32_t height, F const& f) {
    for (uint32_t ty = 0; ty < kHeight; ty += height)
        for (uint32_t tx = 0; tx < kWidth; tx += width)
            for (uint32_t y = ty; y < std::min(ty + height, kHeight); ++y)
                for (uint32_t x = tx; x < std::min(tx + width, kWidth); ++x)
                    f(x, y);
}

// A frame's lookups, one per pixel of a camera above the unit square: where the pixel's ray, at
// a random time, meets the floor or scatters at a random depth in the fog.
inline std::vector<csk::Query> image_points(Dist dist, uint32_t tile_width, uint32_t tile_height) {
    std::mt19937 rng(2);
    std::uniform_real_distribution<float> u(0.f, 1.f);
    std::vector<csk::Query> v;
    v.reserve(kPixels);
    tiles(tile_width, tile_height, [&](uint32_t x, uint32_t y) {
        csk::Query q;
        q.x = {(static_cast<float>(x) + u(rng)) / kWidth,
               (static_cast<float>(y) + u(rng)) / kHeight, dist == kVolume ? u(rng) : 0.f};
        q.u = u(rng);
        q.time = u(rng);
        v.push_back(q);
    });
    return v;
}

// The same camera's rays through the fog.
inline std::vector<csk::RayQuery> image_rays(uint32_t tile_width, uint32_t tile_height) {
    std::vector<csk::RayQuery> v;
    v.reserve(kPixels);
    tiles(tile_width, tile_height, [&](uint32_t x, uint32_t y) {
        csk::RayQuery q;
        q.o = {(static_cast<float>(x) + 0.5f) / kWidth, (static_cast<float>(y) + 0.5f) / kHeight,
               0.f};
        q.d = {0.f, 0.f, 1.f};
        q.t1 = 1.f;
        v.push_back(q);
    });
    return v;
}

inline std::string at(Dist dist, uint32_t n) {
    return std::string("/") + kDistName[dist] + "/n:" + std::to_string(n);
}

} // namespace bench
