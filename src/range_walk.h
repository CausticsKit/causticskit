// The walk of a GPU tree of beam pieces (gpu_pairs.cu): the library's public headers only, as a
// .cu takes.
#pragma once

#include <causticskit/photon.h>

CSK_NAMESPACE_BEGIN
namespace detail {

// A walk over a tree of pieces in kd order (gpu_kd.cu), each range's box at its middle
// (kd_piece_boxes): cuBQL's binary-BVH walk (shrinkingRadiusQuery.h forEachLeaf at 6bd4a51,
// Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved. Apache-2.0; NOTICE),
// changed to these ranges and to a box's key (0 where the query's ray meets it), with Embree's
// rtcPointQuery contract: visit(i) for kd position i may lower bound(), and a range whose box's
// key is not below it is skipped. A range's median is visited on entering it, a leaf's positions
// in turn. The tree is balanced, at most 29 deep below 2^32 nodes, so one entry a level fits.
template <class Key, class Bound, class Visit>
CSK_HD inline void range_walk(Bounds3f const* boxes, uint32_t n, Key&& key, Bound&& bound,
                              Visit&& visit) {
    struct Range {
        uint32_t lo, hi;
        float key;
    };
    auto const at = [&](uint32_t lo, uint32_t hi) {
        return Range{lo, hi, key(boxes[lo + (hi - lo) / 2])};
    };
    Range todo[32];
    int top = 0;
    if (n)
        todo[top++] = at(0, n);
    while (top > 0) {
        Range r = todo[--top];
        while (r.key < bound()) {
            if (r.hi - r.lo <= kLeaf) {
                for (uint32_t i = r.lo; i < r.hi; ++i)
                    visit(i);
                break;
            }
            uint32_t const mid = r.lo + (r.hi - r.lo) / 2;
            visit(mid);
            // The nearer side next (<windows.h> defines near and far).
            Range a = at(r.lo, mid), b = at(mid + 1, r.hi);
            if (b.key < a.key) {
                Range const t = a;
                a = b;
                b = t;
            }
            if (b.key < bound())
                todo[top++] = b;
            r = a;
        }
    }
}

} // namespace detail
CSK_NAMESPACE_END
