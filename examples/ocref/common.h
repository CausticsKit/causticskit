// What every ocref mode shares: its arguments, random numbers, threads, a device, power
// emission, the floor's photon lookup and image output.
#pragma once

#include <opencaustics/opencaustics.hpp>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <thread>
#include <vector>

OC_NAMESPACE_USE

namespace ocref {

using oc::Vec3f;

inline Vec3f normalize(Vec3f v) {
    return v / oc::length(v);
}

// A mode's arguments, those after its name.
struct Args {
    int n;
    char** v;
    char const* at(int i, char const* fallback) const { return i < n ? v[i] : fallback; }
    uint32_t count(int i, uint32_t fallback) const {
        return i < n ? static_cast<uint32_t>(std::strtoul(v[i], nullptr, 10)) : fallback;
    }
};

// SplitMix64 (Steele, Lea & Flood 2014, as Vigna's public-domain splitmix64.c): photon i of
// pass k draws its own numbers, the same on every platform however the photons are split.
// seed and k below 2^16.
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

// f(i) for every i < n, on all the machine's threads.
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

// PLAN.md 7's failures, made to happen so that the hosts' responses can be checked: main's
// options, and the passes that failed or were retried and the guides refused. The devices'
// memory callback refuses every reservation while `refusing` is set.
struct Faults {
    uint32_t every = 0;   // --refuse-passes m: passes p with p mod m = m - 1 are refused
    int64_t capacity = 0; // --capacity n: S0's passes hold n deposits
    bool guide = false;   // --refuse-guide: the Pairs guide's build is refused
    std::atomic<bool> refusing{false};
    std::atomic<uint32_t> failed{0};
    bool any() const { return every || capacity || guide; }
};
inline Faults faults;

// Whether pass p, counting failed ones, is refused.
inline bool refused(uint32_t p) {
    return faults.every && p % faults.every == faults.every - 1;
}

// Refuses every reservation while it lives, if `on`.
struct Refusal {
    explicit Refusal(bool on) { faults.refusing = on; }
    ~Refusal() { faults.refusing = false; }
};

// After a failed build: whether it was refused memory, so that PLAN.md 7's standalone host
// does not count the pass (its index, and SPPM's iteration, stay put) and runs it again.
inline bool not_counted(oc::Device const& dev) {
    if (dev.error() != OC_ERROR_OUT_OF_MEMORY)
        return false;
    ++faults.failed;
    return true;
}

inline oc::Device new_device() {
    oc::DeviceDesc d;
    d.error = [](void*, OCError e, OCSeverity, char const* m) {
        // Faults' failures are counted, not printed.
        if (!faults.any() || (e != OC_ERROR_OUT_OF_MEMORY && e != OC_ERROR_CAPACITY))
            std::fprintf(stderr, "opencaustics: %s\n", m);
    };
    d.memory = [](void*, int64_t, bool post) { return post || !faults.refusing; };
    return oc::Device(d);
}

// A photon walk's bounces, and S1's path tracer's after the floor (MRS bounce_kernel.h:148
// kMaxCausticBounces).
inline constexpr int kMaxBounces = 16;

using Pass = oc::PhotonPass<oc::RgbPhoton>;
using MapView = oc::PhotonMapView<oc::RgbPhoton>;

// Power emission [Jen96]: lights in proportion to their powers, here one light's. An empty
// (false) handle if the build failed.
inline oc::Guide power_guide(oc::Device const& dev, float power) {
    OCEmitter const light{0, 0};
    oc::Guide g(dev);
    return g.build(oc::GuideDesc::power(&light, 1, &power)) ? g : oc::Guide();
}

inline constexpr oc::Luminance kRec709{{0.2126f, 0.7152f, 0.0722f}};

// A camera vertex's lookup at x on a Lambertian floor: the radiance estimate [Jen01c eq.
// 2.8], the kernel's weight standing for 1 / (pi r^2), every radius clipped to r > 0. A host
// evaluates its BSDF f(wo, m[i].dir) per photon; the floor's is albedo / pi. Given a Pairs
// guide's feedback, each photon credits its cell with the luminance it adds [CK20 5].
inline Vec3f radiance(MapView const& m, float albedo, Vec3f x, oc::Kernel k, float r = 0.0f,
                      oc::guide::FeedbackView const& feedback = {}) {
    float const f = albedo / oc::pi<float>;
    Vec3f L{};
    oc::gather(m, oc::Query{x, 0.0f, r}, k, [&](uint32_t i, float w) {
        Vec3f const c = m[i].flux * (f * w);
        oc::guide::credit(feedback, oc::guide::Channel::Surface, m[i].guide, kRec709(c));
        L = L + c;
    });
    return L;
}

// A little-endian PFM of a res x res image, its rows bottom to top.
inline bool write_pfm(char const* path, std::vector<Vec3f> const& img, int res) {
    std::ofstream f(path, std::ios::binary);
    f << "PF\n" << res << ' ' << res << "\n-1.0\n";
    f.write(reinterpret_cast<char const*>(img.data()),
            static_cast<std::streamsize>(img.size() * sizeof(Vec3f)));
    f.close();
    return !f.fail();
}

} // namespace ocref
