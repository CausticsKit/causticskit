// How the benchmarks time the library and the baselines beside it.
#pragma once

#include <benchmark/benchmark.h>
#include <chrono>
#include <cstddef>
#include <exception>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace bench {

inline void check(bool ok, std::string const& what) {
    if (!ok)
        throw std::runtime_error(what);
}

template <class F> double seconds(F const& f) {
    auto const t0 = std::chrono::steady_clock::now();
    f();
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// A baseline, or another way to do the library's work. run() returns the seconds it takes.
struct Rival {
    char const* name;
    std::function<double()> run;
};

// Reports the library's run() as the benchmark's time and each rival as a counter under its
// name, in ms. After one untimed run each, they take turns, so that a drifting clock frequency
// affects all alike.
template <class F>
void measure(benchmark::State& state, F const& run, std::vector<Rival> const& rivals = {}) {
    run();
    for (Rival const& r : rivals)
        r.run();
    std::vector<double> t(rivals.size());
    for (auto _ : state) {
        state.SetIterationTime(run());
        for (std::size_t i = 0; i < rivals.size(); ++i)
            t[i] += rivals[i].run();
    }
    for (std::size_t i = 0; i < rivals.size(); ++i)
        state.counters[rivals[i].name] =
            benchmark::Counter(1e3 * t[i], benchmark::Counter::kAvgIterations);
}

// Registers f(state) as benchmark `name`. If f throws, the benchmark is skipped with the message.
template <class F> void add(std::string const& name, F const& f) {
    benchmark::RegisterBenchmark(name,
                                 [f](benchmark::State& state) {
                                     try {
                                         f(state);
                                     } catch (std::exception const& e) {
                                         state.SkipWithError(e.what());
                                     }
                                 })
        ->UseManualTime()
        ->Unit(benchmark::kMillisecond);
}

} // namespace bench
