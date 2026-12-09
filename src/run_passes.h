// cskPhotonMapRunPasses' loop, over either device's map and store (PLAN.md 7).
#pragma once

#include <causticskit/causticskit.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <new>

#include "device.h"

CSK_NAMESPACE_BEGIN
namespace detail {

// In a handler: its exception's code and message if it is a lack of room, which a build
// over fewer deposits may not run into; else CSK_ERROR_NONE.
inline CSKError out_of_room(char const*& message) {
    try {
        throw;
    } catch (Failure const& f) {
        message = f.what();
        return f.code == CSK_ERROR_CAPACITY || f.code == CSK_ERROR_OUT_OF_MEMORY ? f.code
                                                                                 : CSK_ERROR_NONE;
    } catch (std::bad_alloc const&) {
        message = "out of memory";
        return CSK_ERROR_OUT_OF_MEMORY;
    } catch (...) {
        return CSK_ERROR_NONE;
    }
}

// Photons [0, count) in ranges, in order: clear() empties the map (and a GPU's store),
// trace(first, last) deposits the range, build() builds the map over it and use(first, last)
// reads it. A build out of room is retried over the first half of its range, traced again, while
// the range holds more than one photon and `split`; `run`, the store's, keeps the smaller range
// for later runs. `retrying` is set while such a range is traced, so that its failure is the
// run's to report, once, as a warning. A failed use leaves the map empty (empty(), noexcept).
template <class Clear, class Trace, class Build, class Use, class Empty>
void run_passes(CSKDeviceImpl const& device, uint64_t& run, std::atomic<bool>& retrying, bool split,
                uint64_t count, Clear&& clear, Trace&& trace, Build&& build, Use&& use,
                Empty&& empty) {
    struct Reset {
        std::atomic<bool>& retrying;
        ~Reset() { retrying.store(false, std::memory_order_relaxed); }
    } const reset{retrying};
    for (uint64_t first = 0; first < count;) {
        uint64_t const last = first + (std::min)(split ? run : count, count - first);
        bool const retry = split && last - first > 1;
        clear(); // the last range's map, which use() is done with
        retrying.store(retry, std::memory_order_relaxed);
        trace(first, last);
        retrying.store(false, std::memory_order_relaxed);
        try {
            build();
        } catch (...) {
            char const* message = nullptr;
            CSKError const code = retry ? out_of_room(message) : CSK_ERROR_NONE;
            if (code == CSK_ERROR_NONE)
                throw;
            device.warn(code, message);
            run = (last - first) / 2;
            continue;
        }
        try {
            use(first, last);
        } catch (...) {
            empty();
            throw;
        }
        first = last;
    }
}

} // namespace detail
CSK_NAMESPACE_END
