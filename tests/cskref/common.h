// Shared by every cskref mode: arguments, random numbers, threads, the device, power emission,
// the floor's photon lookup and image output. S0 is the mirror scene (s0.h) and S1 the
// area-light scene (s1.h).
#pragma once

#include <causticskit/causticskit.hpp>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <thread>
#include <vector>

CSK_NAMESPACE_USE

namespace cskref {

using csk::Vec3f;

inline Vec3f normalize(Vec3f v) {
    return v / csk::length(v);
}

// The arguments after the mode's name.
struct Args {
    int n;
    char** v;
    char const* at(int i, char const* fallback) const { return i < n ? v[i] : fallback; }
    uint32_t count(int i, uint32_t fallback) const {
        return i < n ? static_cast<uint32_t>(std::strtoul(v[i], nullptr, 10)) : fallback;
    }
};

// SplitMix64 (Steele, Lea & Flood 2014, as Vigna's public-domain splitmix64.c), one stream per
// photon i of pass k, so the numbers do not depend on how photons are split over threads. seed
// and k are below 2^16.
class Rng {
  public:
    Rng(uint32_t seed, uint32_t k, uint32_t i)
        : s_((uint64_t{seed} << 48) ^ (uint64_t{k} << 32) ^ i) {}
    float uniform() { return static_cast<float>(next() >> 40) * 0x1p-24f; }

  private:
    uint64_t next() {
        uint64_t z = (s_ += 0x9e3779b97f4a7c15u);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9u;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebu;
        return z ^ (z >> 31);
    }
    uint64_t s_;
};

// Calls f(i) for every i < n, on all hardware threads.
template <class F> void parallel_for(uint32_t n, F&& f) {
    std::atomic<uint32_t> next{0};
    std::vector<std::thread> threads(std::max(1u, std::thread::hardware_concurrency()));
    for (std::thread& t : threads)
        t = std::thread([&] {
            for (uint32_t i; (i = next++) < n;)
                f(i);
        });
    for (std::thread& t : threads)
        t.join();
}

// Injected memory and capacity failures, to check how each mode responds: the command-line
// options, and the count of failed passes and refused guides. The device's memory callback
// refuses every reservation while `refusing` is set.
struct Faults {
    uint32_t every = 0;   // --refuse-passes m: passes p with p mod m = m - 1 are refused
    int64_t capacity = 0; // --capacity n: S0's passes hold n deposits
    bool guide = false;   // --refuse-guide: the Pairs guide's build is refused
    std::atomic<bool> refusing{false};
    std::atomic<uint32_t> failed{0};
    bool any() const { return every || capacity || guide; }
};
inline Faults faults;

// Whether pass p is refused. p counts failed passes too.
inline bool refused(uint32_t p) {
    return faults.every && p % faults.every == faults.every - 1;
}

// Refuses every reservation while it lives, if `on`.
struct Refusal {
    explicit Refusal(bool on) { faults.refusing = on; }
    ~Refusal() { faults.refusing = false; }
};

// After a failed build: true if memory was refused. The caller then runs the pass again without
// counting it.
inline bool not_counted(csk::Device const& dev) {
    if (dev.error() != CSK_ERROR_OUT_OF_MEMORY)
        return false;
    ++faults.failed;
    return true;
}

inline csk::Device new_device() {
    csk::DeviceDesc d;
    d.error = [](void*, CSKError e, CSKSeverity, char const* m) {
        // Injected failures are counted, not printed.
        if (!faults.any() || (e != CSK_ERROR_OUT_OF_MEMORY && e != CSK_ERROR_CAPACITY))
            std::fprintf(stderr, "causticskit: %s\n", m);
    };
    d.memory = [](void*, int64_t, bool post) { return post || !faults.refusing; };
    return csk::Device(d);
}

// The most bounces of a photon walk, and of S1's path tracer after the floor. 16 has no source.
inline constexpr int kMaxBounces = 16;

using Pass = csk::PhotonDeposits<csk::RgbPhoton>;
using MapView = csk::PhotonMapView<csk::RgbPhoton>;

// A guide that picks lights in proportion to their power [Jen96], here for one light. Empty
// (false) if the build failed.
inline csk::Guide power_guide(csk::Device const& dev, float power) {
    CSKEmitter const light{0, 0};
    csk::Guide g(dev);
    return g.build(csk::GuideDesc::power(&light, 1, &power)) ? g : csk::Guide();
}

inline constexpr csk::Luminance kRec709{{0.2126f, 0.7152f, 0.0722f}};

// The radiance estimate [Jen01c eq. 2.8] at x on a Lambertian floor. The kernel weight w stands
// for 1 / (pi r^2), and r > 0 clips every photon's radius. Given a Pairs guide's feedback, each
// photon credits its guide cell with the luminance it adds [CK20 5].
inline Vec3f radiance(MapView const& m, float albedo, Vec3f x, csk::Kernel k, float r = 0.0f,
                      csk::guide::FeedbackView const& feedback = {}) {
    float const f = albedo / csk::pi<float>;
    Vec3f L{};
    csk::gather(m, csk::Query{x, 0.0f, r}, k, [&](uint32_t i, float w) {
        Vec3f const c = m[i].flux * (f * w);
        csk::guide::credit(feedback, csk::guide::Channel::Surface, m[i].guide, kRec709(c));
        L = L + c;
    });
    return L;
}

// Writes a res x res image as a little-endian PFM. Rows run bottom to top.
inline bool write_pfm(char const* path, std::vector<Vec3f> const& img, int res) {
    std::ofstream f(path, std::ios::binary);
    f << "PF\n" << res << ' ' << res << "\n-1.0\n";
    f.write(reinterpret_cast<char const*>(img.data()),
            static_cast<std::streamsize>(img.size() * sizeof(Vec3f)));
    f.close();
    return !f.fail();
}

} // namespace cskref
