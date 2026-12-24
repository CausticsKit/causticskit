// What the examples need besides the library: random numbers, threads, error text and image
// output.
#pragma once

#include <causticskit/causticskit.hpp>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

// For a library built with CAUSTICSKIT_API_NAMESPACE.
CSK_NAMESPACE_USE

namespace util {

// SplitMix64 (Steele, Lea & Flood 2014): sample i of stream k draws its own numbers.
struct Rng {
    uint64_t s;
    CSK_HD Rng(uint32_t k, uint32_t i) : s((uint64_t{k} << 32) ^ i) {}
    CSK_HD float uniform() {
        uint64_t z = (s += 0x9e3779b97f4a7c15u);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9u;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebu;
        return static_cast<float>((z ^ (z >> 31)) >> 40) * 0x1p-24f;
    }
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

// Prints the device's error; main's exit code.
inline int fail(csk::Device const& d) {
    std::string m;
    d.error(&m);
    std::fprintf(stderr, "%s\n", m.c_str());
    return 1;
}

// A little-endian PFM, rows bottom to top.
inline bool write_pfm(char const* path, std::vector<csk::Vec3f> const& img, uint32_t width,
                      uint32_t height) {
    std::ofstream f(path, std::ios::binary);
    f << "PF\n" << width << ' ' << height << "\n-1.0\n";
    f.write(reinterpret_cast<char const*>(img.data()),
            static_cast<std::streamsize>(img.size() * sizeof(csk::Vec3f)));
    f.close();
    if (f.fail())
        std::fprintf(stderr, "could not write %s\n", path);
    return !f.fail();
}

} // namespace util
