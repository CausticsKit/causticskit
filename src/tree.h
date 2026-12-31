// The tree of a photon map: the radix tree of the photons' Morton codes [Lau09; Kar12b] with small
// subtrees as leaves, built from the leaves up [Ape14]. The CPU build (photon_map.cpp) and the GPU
// build (gpu_tree.cu) share it, so both make the same tree. It includes public headers only.
#pragma once

#include <causticskit/photon.h>

CSK_NAMESPACE_BEGIN
namespace detail {

// The most photons in a leaf. No source; tested fastest of 8, 12, 16, 24 and 31 on most maps.
inline constexpr uint32_t kLeaf = 24;
static_assert(kLeaf <= kCountMask);

// Spreads the low 21 bits of x three bits apart ([Kar12] expandBits, in 64 bits).
CSK_HD inline uint64_t spread(uint64_t x) {
    x = (x | x << 32) & 0x1F00000000FFFFull;
    x = (x | x << 16) & 0x1F0000FF0000FFull;
    x = (x | x << 8) & 0x100F00F00F00F00Full;
    x = (x | x << 4) & 0x10C30C30C30C30C3ull;
    return (x | x << 2) & 0x1249249249249249ull;
}

// Morton codes of positions over cubic cells, 2^21 along the widest side of a box. A position
// outside the box gets the nearest cell.
struct Morton {
    static constexpr float kCells = 0x1p21f;
    Vec3f lo;
    float per_unit;

    CSK_HD explicit Morton(Bounds3f const& b) : lo(b.lo) {
        float half = 0x1p-100f; // half the widest side; the whole side may overflow
        for (int a = 0; a < 3; ++a)
            half = (max)(half, b.hi[a] * 0.5f - b.lo[a] * 0.5f);
        per_unit = kCells * 0.5f / half;
    }
    CSK_HD uint64_t operator()(Vec3f x) const {
        return code([&](int a) { return cell(x, a); });
    }
    // A second code: the place of x within its cell, or within the box of `crowd` if that is
    // smaller. In double, over two cells' width, as rounding may leave x just outside its cell.
    CSK_HD uint64_t within(Vec3f x, Morton const& crowd) const {
        double const unit = static_cast<double>(per_unit);
        double const finer =
            (max)(0.5 * static_cast<double>(kCells), static_cast<double>(crowd.per_unit) / unit);
        return code([&](int a) {
            double const at = static_cast<double>(x[a]);
            double const place = (at - static_cast<double>(lo[a])) * unit - cell(x, a) + 0.5;
            return nearest((min)(place, (at - static_cast<double>(crowd.lo[a])) * unit) * finer);
        });
    }

  private:
    template <class T> CSK_HD static uint32_t nearest(T c) {
        return static_cast<uint32_t>(c > T(0) ? (c < T(kCells) ? c : T(kCells) - T(1)) : T(0));
    }
    CSK_HD uint32_t cell(Vec3f x, int a) const { // by halves, as in the constructor
        return nearest((x[a] * 0.5f - lo[a] * 0.5f) * (2.0f * per_unit));
    }
    template <class F> CSK_HD static uint64_t code(F const& cell_along) {
        uint64_t code = 0;
        for (int a = 0; a < 3; ++a)
            code |= spread(cell_along(a)) << (2 - a);
        return code;
    }
};

// Whether item i of the sorted codes is in the crowd: the items in cells that hold more than kLeaf
// items. (In a cell that holds fewer than 2 kLeaf items, the middle items are not counted.)
CSK_HD inline bool crowded(uint64_t const* code, uint32_t n, uint32_t i) {
    return (i + kLeaf < n && code[i] == code[i + kLeaf]) ||
           (i >= kLeaf && code[i] == code[i - kLeaf]);
}
// Whether a crowd among n items slows lookups: a lookup at a crowded item (crowd / n of all) visits
// up to crowd / kLeaf leaves, more than one on average. The build then orders items with equal
// codes by a second code (Morton::within), as Embree's Morton builder does
// (builders/bvh_builder_morton.h recreateMortonCodes).
CSK_HD inline bool slows(uint64_t crowd, uint32_t n) {
    return crowd * crowd > uint64_t{kLeaf} * n;
}

// How high in the radix tree neighbours j and j + 1 part: by the exclusive ors of their first and
// second codes, and equal codes by index [Kar12b 4]. Only the order of two values matters [Ape14].
CSK_HD inline uint64_t parting(uint64_t first, uint64_t second, uint32_t j) {
    return first    ? first | uint64_t{1} << 63
           : second ? second >> 1 | uint64_t{1} << 62
                    : j ^ (j + 1);
}

// Items in order. Items j and j + 1 part at part[j].
struct Parts {
    uint64_t const* part; // n - 1 values
    uint32_t n;

    // Whether item i starts a leaf: the smallest subtree with i - 1 and i has more than `most`.
    CSK_HD bool starts_leaf(uint32_t i, uint32_t most) const {
        if (i == 0)
            return true;
        uint32_t lo = i - 1, hi = i; // the items of the subtree found so far
        while (lo > 0 && hi - lo < most && part[lo - 1] < part[i - 1])
            --lo;
        while (hi + 1 < n && hi - lo < most && part[hi] < part[i - 1])
            ++hi;
        return hi - lo >= most;
    }
};

CSK_HD inline PhotonBox join(PhotonBox const& a, PhotonBox const& b) {
    return {(csk::min)(a.lo, b.lo), (max)(a.radius, b.radius), (csk::max)(a.hi, b.hi)};
}

// The tree of n items in order over m > 0 leaves. first[l] is the first item of leaf l. Node j
// lies between leaves j and j + 1.
struct Tree {
    Parts items;
    uint32_t const* first;
    uint32_t m;
    PhotonNode* nodes; // m - 1
    PhotonBox* root;

    // The climb from leaf l [Ape14]: makes the leaf's box from box(i) of its items, then every
    // node above whose other side is done. exchange(j, x) atomically stores x for node j, after
    // the write of the side's box, and returns the old value: 0 for the first side to arrive.
    template <class Box, class Exchange>
    CSK_HD void climb(uint32_t l, Box&& box, Exchange&& exchange) const {
        uint32_t const from = first[l], end = l + 1 < m ? first[l + 1] : items.n;
        PhotonBox b = box(from);
        for (uint32_t i = from + 1; i < end; ++i)
            b = join(b, box(i));
        b.csk_word = from << kCountBits | (end - from);
        for (uint32_t lo = l, hi = l; lo > 0 || hi + 1 < m;) { // the leaves of the subtree
            bool const right = hi + 1 == m || (lo > 0 && items.part[first[lo] - 1] <
                                                             items.part[first[hi + 1] - 1]);
            uint32_t const j = right ? lo - 1 : hi;
            nodes[j].side[right] = b;
            uint32_t const other = exchange(j, (right ? hi : lo) + 1);
            if (other == 0)
                return;
            (right ? lo : hi) = other - 1;
            b = join(nodes[j].side[0], nodes[j].side[1]);
            b.csk_word = j << kCountBits;
        }
        *root = b;
    }
};

} // namespace detail
CSK_NAMESPACE_END
