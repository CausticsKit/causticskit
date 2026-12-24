// The stochastic photon list of [Kern23 3.8] as a visitor of csk::gather or
// csk::optix::gather. It keeps K of the n photons visited, chosen uniformly, and replays each
// at its weight times n / min(n, K). The replayed sum is unbiased, and exact for n <= K.
#pragma once

#include <causticskit/math.h>

CSK_NAMESPACE_BEGIN

namespace detail {

// pcg [JO20, supplement p. 49].
CSK_HD inline uint32_t pcg(uint32_t v) {
    uint32_t const state = v * 747796405u + 2891336453u;
    uint32_t const word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

} // namespace detail

template <uint32_t K> struct KList {
    static_assert(K > 0, "a list keeps at least one photon");
    uint32_t seed = 0; // distinct for each lookup, e.g. from its pixel and pass
    uint32_t n = 0;    // photons visited
    uint32_t index[K] = {};
    float weight[K] = {};

    // The any-hit of [Kern23 Listing 4]: a nested pcg [JO20 4.2], then a multiply-shift to
    // [0, n) (Lemire 2019). Each slot is chosen with a probability within 2^-32 of 1 / n.
    CSK_HD void operator()(uint32_t i, float w) {
        uint32_t j = n++;
        if (j >= K)
            j = static_cast<uint32_t>(uint64_t{detail::pcg(n + detail::pcg(seed))} * n >> 32);
        if (j < K) {
            index[j] = i;
            weight[j] = w;
        }
    }

    template <class V> CSK_HD void replay(V&& visit) const {
        uint32_t const m = (detail::min)(n, K);
        for (uint32_t j = 0; j < m; ++j)
            visit(index[j], weight[j] * (static_cast<float>(n) / static_cast<float>(m)));
    }
};

CSK_NAMESPACE_END
