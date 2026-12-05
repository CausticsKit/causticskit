// What the fuzz targets share: an aborting check, floats of every bit pattern, and a device
// that runs its tasks on the calling thread and refuses the reservation the input picks.
#pragma once

#include <opencaustics/opencaustics.hpp>

#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fuzzer/FuzzedDataProvider.h>
#include <utility>

// A broken contract aborts, so libFuzzer keeps the input (libxml2 fuzz/fuzz.c).
#define OC_FUZZ_CHECK(c)                                                                           \
    ((c) ? void(0) : (std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #c), std::abort()))

namespace ocfuzz {

// Uber H3's fuzzers read raw doubles: NaNs, infinities and subnormals come for free.
inline float any_float(FuzzedDataProvider& p) {
    return std::bit_cast<float>(p.ConsumeIntegral<uint32_t>());
}

// A device made once per process (libFuzzer: "must be fast"), its tasks on the calling thread
// ("as deterministic as possible"). Its memory function refuses the input's `refuse`-th
// reservation, as libxml2 fails its failurePos-th malloc, and counts the bytes it granted,
// which must return to 0 (Embree verify.cpp's monitor).
struct Serial {
    uint64_t calls = 0, refuse = 0; // 1-based; 0 refuses none
    bool refused = false;
    int64_t granted = 0;
    oc::Device device;

    Serial() {
        oc::DeviceDesc d;
        d.dispatch = [](void*, uint32_t n, OCTaskFunction task, void* task_user) {
            for (uint32_t i = 0; i < n; ++i)
                task(task_user, i);
        };
        d.memory = memory;
        d.memory_user = this;
        device = oc::Device(d);
        OC_FUZZ_CHECK(device);
    }

    // OCMemoryFunction, in the shape of Embree's monitor too.
    static bool memory(void* user, int64_t bytes, bool post) {
        auto& s = *static_cast<Serial*>(user);
        if (!post && ++s.calls == s.refuse) {
            s.refused = true;
            return false;
        }
        s.granted += bytes;
        return true;
    }

    // An input's budget is 1 to 64 MiB, never 0, which is unlimited (opencaustics.h).
    void start(FuzzedDataProvider& p) {
        calls = 0;
        refuse = p.ConsumeIntegral<uint8_t>();
        OC_FUZZ_CHECK(device.set_memory_budget(p.ConsumeIntegralInRange<int64_t>(1, 64 << 20)));
    }
    // The call's error, taken: OC_ERROR_OUT_OF_MEMORY if the refusal met it (libxml2's fuzzers).
    OCError error() {
        OCError const e = device.error();
        OC_FUZZ_CHECK(!std::exchange(refused, false) || e == OC_ERROR_OUT_OF_MEMORY);
        return e;
    }
    // Everything released: the device holds nothing, and the granted bytes balance.
    void finish() {
        OC_FUZZ_CHECK(error() == OC_ERROR_NONE);
        OC_FUZZ_CHECK(device.stat("memory.bytes") == 0.0 && granted == 0);
    }
};

inline Serial& serial() {
    static Serial s;
    return s;
}

} // namespace ocfuzz
