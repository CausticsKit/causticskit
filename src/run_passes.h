// The loop of cskPhotonMapRunPasses, shared by the CPU and GPU maps and stores.
#pragma once

#include <causticskit/causticskit.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <new>

#include "device.h"

CSK_NAMESPACE_BEGIN
namespace detail {

// Call in a catch handler. Returns the code and message of the current exception if it reports
// a lack of room, which a build over fewer deposits may avoid. Otherwise returns CSK_ERROR_NONE.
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

// Runs photons [0, count) in consecutive ranges: clear() empties the map (noexcept), trace(first,
// last) deposits a range, build() builds the map and use(first, last) reads it. With `split`, a
// build that runs out of room is retried over the first half of its range, and the store's `run`
// keeps the smaller range for later runs. `retrying` is set while a range that would be retried
// is traced, so that its failure is reported here once, as a warning. A failed use empties the map.
template <class Clear, class Trace, class Build, class Use>
void run_passes(CSKDeviceImpl const& device, uint64_t& run, std::atomic<bool>& retrying, bool split,
                uint64_t count, Clear&& clear, Trace&& trace, Build&& build, Use&& use) {
    struct Reset {
        std::atomic<bool>& retrying;
        ~Reset() { retrying.store(false, std::memory_order_relaxed); }
    } const reset{retrying};
    for (uint64_t first = 0; first < count;) {
        uint64_t const last = first + (std::min)(split ? run : count, count - first);
        bool const retry = split && last - first > 1;
        clear(); // the previous range's map, which use() has finished with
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
            clear();
            throw;
        }
        first = last;
    }
}

} // namespace detail
CSK_NAMESPACE_END
