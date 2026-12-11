// Photon culling [Kern et al. 2023 sec. 3.7]: a binary hash-grid mask marked around the
// points where photons will be collected, so a photon pass stores only the photons some
// lookup can find. Valid only where those points are known before the photons are stored:
// SPPM's visible points, or Kern's first diffuse camera hits. Not where they are found after,
// as a path tracer's caustic lookups at the vertices its paths reach (CK20 Fig. 2's order).
// The estimate is unchanged only for radii the stored set does not set (PerQuery, Global,
// Deposited); never with Knn, timed or not, whose kept photons' radii grow as their culled
// neighbours go.
// Never a frustum cull: a point seen through a mirror or glass is marked where it is, and
// "naive frustum culling cannot be used" there (Kern p. 11). Kern measured it 6% slower on
// Caustic Glass, where few photons are culled, and 10-20% faster on larger scenes (sec. 4.5,
// Table 4). Use: clear the mask, mark each point with the position and radius its lookup
// will take, as floats, then store a photon only if the mask keeps it.
#pragma once

#include <causticskit/math.h>

#if defined(_MSC_VER) && !defined(__CUDA_ARCH__)
#include <intrin.h>
#endif

CSK_NAMESPACE_BEGIN

namespace detail {

// Kern's mask size, which "performed the best" on their hardware (sec. 4.5); a bit a cell,
// 512 KiB, where Kern's texture held a byte.
inline constexpr uint32_t kCullCells = 1u << 22;

// A coordinate's cell, clamped to +-2^30 so it converts and NaN taking the lowest. floor,
// the product's rounding and the clamp are monotone, so a coordinate between two others
// falls in a cell between theirs.
CSK_HD inline int32_t cull_cell(float x, float inv_cell) {
    float const c = std::floor(x * inv_cell);
    return static_cast<int32_t>(c > 0x1p30f ? 0x1p30f : c >= -0x1p30f ? c : -0x1p30f);
}

// Teschner et al. 2003's spatial hash, mixed by Wang 2007's hash32shiftmult (Kern hashes with
// Wang's) so that the table's low bits depend on every bit of the cell.
CSK_HD inline uint32_t cull_hash(int32_t x, int32_t y, int32_t z) {
    uint32_t h = (static_cast<uint32_t>(x) * 73856093u) ^ (static_cast<uint32_t>(y) * 19349663u) ^
                 (static_cast<uint32_t>(z) * 83492791u);
    h = (h ^ 61u) ^ (h >> 16);
    h *= 9u;
    h ^= h >> 4;
    h *= 0x27d4eb2du;
    h ^= h >> 15;
    return h & (kCullCells - 1);
}

CSK_HD inline void atomic_or(uint32_t* p, uint32_t v) {
#if defined(__CUDA_ARCH__)
    atomicOr(p, v);
#elif defined(_MSC_VER)
    _InterlockedOr(reinterpret_cast<long volatile*>(p), static_cast<long>(v));
#else
    __atomic_fetch_or(p, v, __ATOMIC_RELAXED);
#endif
}

CSK_HD inline uint32_t atomic_load(uint32_t const* p) {
#if defined(__CUDA_ARCH__) || defined(_MSC_VER)
    return *static_cast<uint32_t const volatile*>(p);
#else
    return __atomic_load_n(p, __ATOMIC_RELAXED);
#endif
}

} // namespace detail

// A mask's bits and cells (CSKCullMaskData). The default view keeps every photon.
struct CullMaskView {
    uint32_t* bits = nullptr; // kCullCells bits
    float inv_cell = 0.0f;    // 1 / the cells' edge

    // Marks every cell a ball of radius r about x overlaps, from any thread: a photon a
    // lookup of radius r at x finds (d^2 < r^2, by the float test) lies in one, because
    // each coordinate's cell is monotone in it. A ball no wider than the mask's radius
    // overlaps at most 8 cells, Kern's nearest eight (Listing 3), and a wider one more, as
    // pbrt-v4's grid inserts its visible points; past kCullCells, or for a NaN or negative
    // r, all of them.
    CSK_HD void mark(Vec3f x, float r) const {
        if (!bits)
            return;
        int32_t lo[3], hi[3];
        uint64_t cells = 1;
        for (int a = 0; a < 3; ++a) {
            lo[a] = detail::cull_cell(x[a] - r, inv_cell);
            hi[a] = detail::cull_cell(x[a] + r, inv_cell);
            cells *= static_cast<uint64_t>(static_cast<int64_t>(hi[a]) - lo[a] + 1);
            cells = (detail::min)(cells, uint64_t{detail::kCullCells} + 1);
        }
        if (cells > detail::kCullCells || !(r >= 0.0f)) {
            for (uint32_t w = 0; w < detail::kCullCells / 32; ++w)
                detail::atomic_or(bits + w, ~0u);
            return;
        }
        for (int32_t k = lo[2]; k <= hi[2]; ++k)
            for (int32_t j = lo[1]; j <= hi[1]; ++j)
                for (int32_t i = lo[0]; i <= hi[0]; ++i) {
                    uint32_t const h = detail::cull_hash(i, j, k);
                    detail::atomic_or(bits + (h >> 5), 1u << (h & 31u));
                }
    }

    // False only if no marked ball can reach a photon at x; hash collisions keep extra
    // photons, never lose one.
    CSK_HD bool keeps(Vec3f x) const {
        if (!bits)
            return true;
        uint32_t const h =
            detail::cull_hash(detail::cull_cell(x.x, inv_cell), detail::cull_cell(x.y, inv_cell),
                              detail::cull_cell(x.z, inv_cell));
        return (detail::atomic_load(bits + (h >> 5)) >> (h & 31u) & 1u) != 0;
    }
};

CSK_NAMESPACE_END
