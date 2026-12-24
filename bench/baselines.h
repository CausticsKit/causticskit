// The baselines of the photon map benchmarks (bench/README.md, Baselines): nanoflann's kd-tree,
// and the grid of visible points of pbrt-v4's SPPM.
#pragma once

#include <causticskit/math.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <nanoflann.hpp>
#include <span>
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>
#include <vector>

CSK_NAMESPACE_USE

namespace baseline {

// The dataset adaptor for nanoflann's KDTreeSingleIndexAdaptor: positions only, 12 bytes each.
struct Points {
    std::span<std::array<float, 3> const> p;

    std::size_t kdtree_get_point_count() const { return p.size(); }
    float kdtree_get_pt(std::size_t i, std::size_t dim) const { return p[i][dim]; }
    template <class Box> bool kdtree_get_bbox(Box&) const { return false; }
};
using KdTree =
    nanoflann::KDTreeSingleIndexAdaptor<nanoflann::L2_Simple_Adaptor<float, Points>, Points, 3>;

// A result set like nanoflann's RadiusResultSet, but without a list: calls visit(i, d2) for
// each point nearer than r2. The search itself tests the distance (dist < worstDist()).
template <class Visit> struct Within {
    using DistanceType = float;
    using IndexType = uint32_t;
    float r2;
    Visit visit;

    bool addPoint(float d2, uint32_t i) {
        visit(i, d2);
        return true;
    }
    float worstDist() const { return r2; }
    bool full() const { return true; }
    void sort() const {}
};
template <class Visit> Within(float, Visit) -> Within<Visit>;

// A visible point as the grid reads it: the position and radius of pbrt-v4's SPPMPixel.
struct GridPoint {
    csk::Vec3f p;
    float r;
};

// The grid of visible points of pbrt-v4's SPPMIntegrator (cpu/integrators.cpp at 20e41fd;
// pbrt-v3 16.2.5-16.2.6), written without pbrt's code, which is Apache-2.0 only: a hashed table of
// lock-free lists. A visible point is on the list of every cell that its ball's box overlaps, and
// a photon reads its own cell's list.
class SppmGrid {
  public:
    // Builds over `points`, which are kept by address and have radius > 0. The table's size is
    // the least prime >= the film's `pixels`, as in pbrt-v4.
    void build(std::span<GridPoint const> points, uint32_t pixels) {
        auto const n = static_cast<uint32_t>(points.size());
        table_ = std::vector<std::atomic<Node*>>(next_prime(pixels));
        if (n == 0)
            return;
        box_ = {};
        float widest_r = 0.0f;
        for (GridPoint const& v : points) {
            box_ = expand(expand(box_, v.p - csk::Vec3f(v.r)), v.p + csk::Vec3f(v.r));
            widest_r = (std::max)(widest_r, v.r);
        }
        csk::Vec3f const d = box_.diagonal();
        float const widest = (std::max)({d.x, d.y, d.z});
        auto const base = static_cast<float>(static_cast<int32_t>(widest / widest_r));
        for (int a = 0; a < 3; ++a)
            res_[a] = (std::max)(static_cast<int32_t>(base * d[a] / widest), 1);
        used_ = 0;
        tbb::parallel_for(tbb::blocked_range<uint32_t>(0, n, kNodes), [&](auto const& range) {
            Node *next = nullptr, *end = nullptr;
            for (uint32_t i = range.begin(); i < range.end(); ++i) {
                GridPoint const& v = points[i];
                int32_t lo[3], hi[3];
                cell(v.p - csk::Vec3f(v.r), lo);
                cell(v.p + csk::Vec3f(v.r), hi);
                for (int32_t z = lo[2]; z <= hi[2]; ++z)
                    for (int32_t y = lo[1]; y <= hi[1]; ++y)
                        for (int32_t x = lo[0]; x <= hi[0]; ++x) {
                            if (next == end)
                                end = (next = block()) + kNodes;
                            Node* const node = next++;
                            node->point = &v;
                            std::atomic<Node*>& head = table_[hash(x, y, z) % table_.size()];
                            node->next = head;
                            while (!head.compare_exchange_weak(node->next, node)) {
                            }
                        }
            }
        });
    }

    // Calls visit(point) for each entry on the list of x's cell. The list also holds the points
    // of other cells that hash to the same slot, so a point may be visited more than once.
    template <class Visit> void walk(csk::Vec3f x, Visit&& visit) const {
        int32_t c[3];
        if (!cell(x, c))
            return;
        for (Node const* node =
                 table_[hash(c[0], c[1], c[2]) % table_.size()].load(std::memory_order_relaxed);
             node; node = node->next)
            visit(*node->point);
    }

  private:
    // pbrt's SPPMPixelListNode.
    struct Node {
        GridPoint const* point;
        Node* next;
    };
    // Nodes that a range takes at once. No source: large enough that block() rarely locks.
    static constexpr uint32_t kNodes = 1024;

    // The least prime >= n (pbrt-v4 NextPrime, util/math.cpp).
    static uint32_t next_prime(uint32_t n) {
        for (n |= 1u;; n += 2)
            for (uint32_t d = 3;; d += 2) {
                if (d * d > n)
                    return n;
                if (n % d == 0)
                    break;
            }
    }

    // MurmurHash64A (Appleby, public domain) of the cell with seed 0: pbrt-v4's Hash(Point3i)
    // (util/hash.h).
    static uint64_t hash(int32_t x, int32_t y, int32_t z) {
        constexpr uint64_t m = 0xc6a4a7935bd1e995ull;
        auto const mix = [](uint64_t v) { return v ^ v >> 47; };
        uint64_t const k =
            mix((uint64_t{static_cast<uint32_t>(y)} << 32 | static_cast<uint32_t>(x)) * m) * m;
        uint64_t const h = (((12 * m) ^ k) * m ^ static_cast<uint32_t>(z)) * m;
        return mix(mix(h) * m);
    }

    // Sets c to x's cell, clamped to the grid. Returns whether x lies in the grid (pbrt-v4 ToGrid).
    bool cell(csk::Vec3f x, int32_t c[3]) const {
        bool in = true;
        for (int a = 0; a < 3; ++a) {
            auto const i = static_cast<int32_t>(static_cast<float>(res_[a]) *
                                                ((x[a] - box_.lo[a]) / (box_.hi[a] - box_.lo[a])));
            in &= i >= 0 && i < res_[a];
            c[a] = std::clamp(i, 0, res_[a] - 1);
        }
        return in;
    }

    // A range's next block of nodes: a bump allocator per range, as pbrt's ScratchBuffer
    // (util/memory.h) is per thread. Blocks are kept between builds; pbrt frees all but the latest.
    Node* block() {
        std::scoped_lock const lock(m_);
        if (used_ == blocks_.size())
            blocks_.emplace_back(new Node[kNodes]);
        return blocks_[used_++].get();
    }

    std::vector<std::atomic<Node*>> table_;
    csk::detail::Bounds3f box_;
    int32_t res_[3] = {1, 1, 1};
    std::mutex m_;
    std::vector<std::unique_ptr<Node[]>> blocks_;
    std::size_t used_ = 0;
};

} // namespace baseline
