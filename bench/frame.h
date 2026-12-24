// Runs a frame's lookups on the host's threads.
#pragma once

#include <benchmark/benchmark.h>
#include <cstddef>
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>

#include "measure.h"

namespace bench {

// Lookups per task: a renderer's tile of 32 x 32 pixels.
inline constexpr std::size_t kTile = 32, kTask = kTile * kTile;

// The seconds to run f(j) for every j < n on all CPUs. Each task sums its results.
template <class F> double frame(std::size_t n, F const& f) {
    return seconds([&] {
        tbb::parallel_for(
            tbb::blocked_range<std::size_t>(0, n, kTask),
            [&](tbb::blocked_range<std::size_t> const& r) {
                auto sum = f(r.begin());
                for (std::size_t j = r.begin() + 1; j < r.end(); ++j)
                    sum = sum + f(j);
                benchmark::DoNotOptimize(sum);
            },
            tbb::simple_partitioner{});
    });
}

} // namespace bench
