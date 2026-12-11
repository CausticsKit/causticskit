// A timed beam's time width on a GPU (gpu_knn.cu), as the CPU build's stage sets it
// (beam_map.cpp set_time_radii), the segment distance both take, and the walk of a GPU tree of
// beams or pieces: the library's public headers only, as a .cu takes.
#pragma once

#include <causticskit/beam.h>

#include "knn.h"

CSK_NAMESPACE_BEGIN
namespace detail {

// The squared distance from x to the nearest point of b's segment.
CSK_HD inline float segment_distance2(beam::Header const& b, Vec3f x) {
    Vec3f const d = b.p1 - b.p0;
    float const s = clamp(dot(x - b.p0, d) / (max)(dot(d, d), 1e-20f), 0.0f, 1.0f);
    return length_squared(b.p0 + d * s - x);
}

// A walk over a tree of beams or pieces in kd order (gpu_kd.cu), each range's box at its middle
// (kd_beam_boxes, kd_piece_boxes): cuBQL's binary-BVH walk (shrinkingRadiusQuery.h forEachLeaf
// at 6bd4a51, Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// Apache-2.0; NOTICE), changed to these ranges and to a box's key (its squared distance from a
// point, or 0 where a ray meets it), with Embree's rtcPointQuery contract: visit(i) for kd
// position i may lower bound(), and a range whose box's key is not below it is skipped. A range's
// median is visited on entering it, a leaf's positions in turn. The tree is balanced, at most 29
// deep below 2^32 nodes, so one entry a level fits.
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

// The CPU's set_time_radii for beam i of n, the tree's beams[index[p]] at kd position p: its half
// width from the Np + 1 = kept nearest in time among its own photon's images and those of the
// M nearest timed beams with another t (`times[j].h < 1`, read alone), by distance from its
// midpoint to their segments, the search's radius starting at max_radius and, once M are held,
// the M-th distance's square root, as the CPU's stage keeps it (so a candidate is taken while
// d2 < radius * radius). 1 where its photon and those found are fewer than kept. Equal to the
// CPU's bit for bit where both compile without contraction and no squared difference, distance
// or time difference is subnormal (the CPU's stage flushes them, fp_env.h), but where a further
// candidate lies as near as the radius's round trip to the M-th, which either search keeps by
// its order, or one whose radius is below its coordinates' rounding as near the search's radius.
template <class Index, class Neighbours, class Images>
CSK_HD inline float beam_time_width(beam::Header const* beams, PhotonTime const* times,
                                    uint32_t const* index, Bounds3f const* boxes, uint32_t n,
                                    uint32_t i, Index M, Index kept, float max_radius,
                                    Neighbours nb, Images images) {
    beam::Header const& b = beams[i];
    float const t = times[i].t;
    Vec3f const at = 0.5f * (b.p0 + b.p1);
    float radius = max_radius;
    Index k = 0;
    range_walk(
        boxes, n,
        [&](Bounds3f const& box) { return length_squared(box_offset(at, box.lo, box.hi)); },
        [&] { return radius * radius; },
        [&](uint32_t p) {
            uint32_t const j = index[p];
            if (times[j].t == t || !(times[j].h < 1.0f))
                return;
            float const d2 = segment_distance2(beams[j], at);
            if (!(d2 < radius * radius))
                return;
            TimeNeighbour const e{d2, times[j].t};
            if (k == M) {
                replace_top(nb, M, e);
            } else {
                nb[k++] = e;
                sift_up(nb, k);
            }
            if (k == M)
                radius = std::sqrt(nb[0].d2);
        });
    if (k + 1 < kept)
        return 1.0f;
    // Its own photon's images as the CPU's stage writes them.
    Index m = 0;
    add_image(images, kept, m, TimeImage{0.0f, 0.0f});
    add_image(images, kept, m, TimeImage{2.0f * t, 0.0f});
    add_image(images, kept, m, TimeImage{2.0f - 2.0f * t, 0.0f});
    for (Index j = 0; j < k; ++j)
        add_images(images, kept, m, t, nb[j]);
    return (min)(images[0].dt, 1.0f);
}

} // namespace detail
CSK_NAMESPACE_END
