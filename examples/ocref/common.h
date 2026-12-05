// What every ocref mode shares: its arguments, random numbers, a device and image output.
#pragma once

#include <opencaustics/opencaustics.hpp>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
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

// A mode whose plan-m4 item has not landed.
inline int pending(char const* mode, char const* item) {
    std::fprintf(stderr, "ocref %s: lands with plan-m4 %s\n", mode, item);
    return 2;
}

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

inline oc::Device new_device() {
    oc::DeviceDesc d;
    d.error = [](void*, OCError, OCSeverity, char const* m) {
        std::fprintf(stderr, "opencaustics: %s\n", m);
    };
    return oc::Device(d);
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
