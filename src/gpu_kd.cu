// The photon map's kd order on the device, so that a pass's deposits need not leave it: the tree
// of photon_map.cpp's build_range (a range's median along its widest axis at its middle, ranges
// of kLeaf or fewer unsplit) by Wald's one sort a level, of the points by tag then coordinate
// ("GPU-friendly, Parallel, and (Almost-)In-Place Construction of Left-Balanced k-d Trees",
// arXiv:2211.00120, 2022, sec. 3.1), the two in one 64-bit key as its sec. 7.1 suggests. That
// layout is not left-balanced: a range follows from an index alone, so the tag is the index's
// slot among the level's ranges and the medians placed above them (slot). The axis is the CPU
// build's, of the range's tight bounds, which atomics find a level at a time.
#include <algorithm>
#include <cstring>
#include <cub/device/device_radix_sort.cuh>
#include <cuda_runtime_api.h>
#include <utility>

#include "gpu_kernels.h"

CSK_NAMESPACE_BEGIN
namespace detail {
namespace {

// A float's bits in its order, as CUB's radix sort twiddles a float key (-0 below +0, which
// compare equal: either order is a tree).
CSK_HD inline uint32_t ordered(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return u ^ (static_cast<uint32_t>(static_cast<int32_t>(u) >> 31) | 0x80000000u);
}
CSK_HD inline float unordered(uint32_t u) {
    u ^= ((u >> 31) - 1u) | 0x80000000u;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

// The levels that split: a level's widest range is half the one before's.
CSK_HD inline uint32_t split_levels(uint32_t n) {
    uint32_t levels = 0;
    for (; n > kLeaf; n /= 2)
        ++levels;
    return levels;
}

struct Range {
    uint32_t lo, hi, code; // code numbers the ranges at `depth`, the first split in its top bit
    uint32_t depth;        // the splits that made the range
    bool placed;           // the index is a range's median already, or in a leaf
};

// Index i's range after `level` splits.
__device__ inline Range range_at(uint32_t i, uint32_t n, uint32_t level) {
    Range r{0u, n, 0u, 0u, false};
    for (; r.depth < level && r.hi - r.lo > kLeaf; ++r.depth) {
        uint32_t const mid = r.lo + (r.hi - r.lo) / 2;
        if (i == mid) {
            r.placed = true;
            return r;
        }
        r.code = 2 * r.code + (i > mid);
        if (i < mid)
            r.hi = mid;
        else
            r.lo = mid + 1;
    }
    r.placed = r.hi - r.lo <= kLeaf;
    return r;
}

// The range's slot in the in-order numbering of a complete tree `level` deep, 2^(level + 1) - 1
// slots: a range of depth d spans 2^(level - d + 1) - 1, a median placed there takes the middle
// one and a leaf the first. Slots never fall as indices rise, and take level + 1 bits.
__device__ inline uint32_t slot(Range const& r, uint32_t level) {
    uint32_t const below = level - r.depth;
    return r.hi - r.lo > kLeaf && r.placed ? ((2 * r.code + 1) << below) - 1
                                           : r.code << (below + 1);
}

// A level's key bits: its slot's above the coordinate's 32.
inline int end_bit(uint32_t level) {
    return 33 + static_cast<int>(level);
}

// Where a range's bounds are among all levels': six words, the lower corner's ordered bits and
// the upper's complemented, so that every word starts at ~0 and only falls.
__device__ inline std::size_t bounds_at(uint32_t level, uint32_t code) {
    return std::size_t{6} * ((1u << level) - 1 + code);
}

__global__ void iota_kernel(uint32_t* index, uint32_t n) {
    uint32_t const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        index[i] = i;
}

// The bounds of each range of `level` still to split; at level 0 the deposits' box, whatever
// their number. The plain read spares the atomic where it would change nothing.
__global__ void bounds_kernel(PhotonNode const* nodes, uint32_t const* index, uint32_t n,
                              uint32_t level, uint32_t* bounds) {
    uint32_t const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    Range const r = range_at(i, n, level);
    if (level && r.placed)
        return;
    uint32_t* const b = bounds + bounds_at(level, r.code);
    Vec3f const p = nodes[index[i]].pos;
    for (int a = 0; a < 3; ++a) {
        uint32_t const v = ordered(p[a]);
        if (v < b[a])
            atomicMin(&b[a], v);
        if (~v < b[3 + a])
            atomicMin(&b[3 + a], ~v);
    }
}

// The key: the slot in the upper half; in the lower, an index already placed keeps its place,
// and others sort by the coordinate along their range's widest axis (photon_map.cpp's split).
// The node the sort leaves at a range's middle splits it.
__global__ void keys_kernel(PhotonNode const* nodes, uint32_t const* index, uint32_t n,
                            uint32_t level, uint32_t const* bounds, uint64_t* keys, uint8_t* axis) {
    uint32_t const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    Range const r = range_at(i, n, level);
    if (r.placed) {
        keys[i] = uint64_t{slot(r, level)} << 32 | i;
        return;
    }
    uint32_t const* const b = bounds + bounds_at(level, r.code);
    Bounds3f box;
    for (int a = 0; a < 3; ++a) {
        box.lo[a] = unordered(b[a]);
        box.hi[a] = unordered(~b[3 + a]);
    }
    int const a = box.max_extent();
    keys[i] = uint64_t{slot(r, level)} << 32 | ordered(nodes[index[i]].pos[a]);
    if (i == r.lo + (r.hi - r.lo) / 2)
        axis[i] = static_cast<uint8_t>(a);
}

__global__ void nodes_kernel(PhotonNode const* from, uint32_t const* index, uint8_t const* axis,
                             uint32_t n, PhotonNode* to) {
    uint32_t const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    PhotonNode p = from[index[i]];
    p.csk_axis = axis[i];
    to[i] = p;
}

template <class W>
__global__ void rows_kernel(W const* from, uint32_t words, uint32_t const* index, uint32_t n,
                            unsigned char* to, std::size_t pitch) {
    uint32_t const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    W const* const f = from + std::size_t{index[i]} * words;
    auto* const t = reinterpret_cast<W*>(to + i * pitch);
    for (uint32_t w = 0; w < words; ++w)
        t[w] = f[w];
}

// photon_map.cpp reach_range for the ranges of `depth`, those below it done.
__global__ void reach_kernel(PhotonNode* nodes, uint32_t n, uint32_t depth) {
    uint32_t const code = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t lo, hi;
    if (code >> depth || !level_range(n, depth, code, lo, hi))
        return;
    uint32_t const mid = lo + (hi - lo) / 2;
    float r = 0.0f;
    if (hi - lo <= kLeaf) {
        for (uint32_t i = lo; i < hi; ++i)
            r = fmaxf(r, nodes[i].radius);
    } else {
        // Each side holds kLeaf / 2 nodes at least, so has a middle.
        r = fmaxf(nodes[mid].radius, fmaxf(nodes[lo + (mid - lo) / 2].csk_reach,
                                           nodes[mid + 1 + (hi - mid - 1) / 2].csk_reach));
    }
    nodes[mid].csk_reach = r;
}

// The boxes of `depth`'s ranges in a tree of beams or pieces (beam_widths.h range_walk), those
// below it done, each at its range's middle as reach_kernel keeps reach: a leaf's its items'
// boxes, a split range's its median's and its two sides'. box(i) is kd position i's.
template <class BoxAt>
__global__ void range_box_kernel(BoxAt box, uint32_t n, uint32_t depth, Bounds3f* boxes) {
    uint32_t const code = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t lo, hi;
    if (code >> depth || !level_range(n, depth, code, lo, hi))
        return;
    uint32_t const mid = lo + (hi - lo) / 2;
    Bounds3f b = box(mid);
    auto const add = [&b](Bounds3f const& c) {
        b = {(csk::min)(b.lo, c.lo), (csk::max)(b.hi, c.hi)};
    };
    if (hi - lo <= kLeaf) {
        for (uint32_t i = lo; i < hi; ++i)
            add(box(i));
    } else {
        add(boxes[lo + (mid - lo) / 2]);
        add(boxes[mid + 1 + (hi - mid - 1) / 2]);
    }
    boxes[mid] = b;
}

struct BeamBoxAt {
    beam::Header const* beams;
    uint32_t const* index;
    __device__ Bounds3f operator()(uint32_t i) const { return beam::bounds(beams[index[i]]); }
};

struct PieceBoxAt {
    Box const* boxes;
    uint32_t const* index;
    __device__ Bounds3f operator()(uint32_t i) const {
        Box const& b = boxes[index[i]];
        return {{b.lo[0], b.lo[1], b.lo[2]}, {b.hi[0], b.hi[1], b.hi[2]}};
    }
};

template <class BoxAt>
cudaError_t range_boxes(BoxAt box, uint32_t n, Bounds3f* boxes, void* stream) {
    for (uint32_t depth = split_levels(n) + 1; depth-- > 0;)
        range_box_kernel<<<blocks(uint64_t{1} << depth), kBlock, 0,
                           static_cast<cudaStream_t>(stream)>>>(box, n, depth, boxes);
    return cudaPeekAtLastError();
}

// kd_order's scratch for n deposits, as offsets: two buffers of keys and two of indices for the
// sort's passes, every level's bounds, a node's axis each, and CUB's own.
struct Scratch {
    std::size_t keys[2], index[2], bounds, axis, sort;
    std::size_t bounds_bytes, sort_bytes, bytes;
};

cudaError_t scratch_of(uint32_t n, Scratch& s) {
    s.sort_bytes = 0;
    cub::DoubleBuffer<uint64_t> keys;
    cub::DoubleBuffer<uint32_t> index;
    cudaError_t e = cudaSuccess;
    // CUB's scratch for every level's key bits.
    for (uint32_t level = 0, levels = split_levels(n); level < levels && e == cudaSuccess;
         ++level) {
        std::size_t bytes = 0;
        e = cub::DeviceRadixSort::SortPairs(nullptr, bytes, keys, index, static_cast<int>(n), 0,
                                            end_bit(level));
        s.sort_bytes = std::max(s.sort_bytes, bytes);
    }
    s.bytes = 0;
    auto const take = [&](std::size_t bytes) {
        return std::exchange(s.bytes, s.bytes + (bytes + 15) / 16 * 16);
    };
    for (auto& k : s.keys)
        k = take(std::size_t{n} * sizeof(uint64_t));
    for (auto& i : s.index)
        i = take(std::size_t{n} * sizeof(uint32_t));
    s.bounds_bytes = (std::size_t{1} << split_levels(n)) * 6 * sizeof(uint32_t);
    s.bounds = take(s.bounds_bytes);
    s.axis = take(n);
    s.sort = take(s.sort_bytes);
    return e;
}

} // namespace

int kd_order_bytes(uint32_t n, std::size_t& bytes) noexcept {
    Scratch s;
    cudaError_t const e = scratch_of(n, s);
    bytes = s.bytes;
    return e;
}

int kd_order(void const* nodes, uint32_t n, void* scratch, KdOrder& order, void* stream) noexcept {
    auto const st = static_cast<cudaStream_t>(stream);
    auto const* const p = static_cast<PhotonNode const*>(nodes);
    auto* const base = static_cast<unsigned char*>(scratch);
    Scratch s;
    cudaError_t e = scratch_of(n, s);
    auto* const bounds = reinterpret_cast<uint32_t*>(base + s.bounds);
    uint8_t* const axis = base + s.axis;
    if (e == cudaSuccess)
        e = cudaMemsetAsync(bounds, 0xFF, s.bounds_bytes, st);
    if (e == cudaSuccess)
        e = cudaMemsetAsync(axis, 0, n, st);
    if (e != cudaSuccess)
        return e;
    cub::DoubleBuffer<uint64_t> keys(reinterpret_cast<uint64_t*>(base + s.keys[0]),
                                     reinterpret_cast<uint64_t*>(base + s.keys[1]));
    cub::DoubleBuffer<uint32_t> index(reinterpret_cast<uint32_t*>(base + s.index[0]),
                                      reinterpret_cast<uint32_t*>(base + s.index[1]));
    iota_kernel<<<blocks(n), kBlock, 0, st>>>(index.Current(), n);
    // Level 0's bounds are the deposits' box, which a map of one leaf has too.
    bounds_kernel<<<blocks(n), kBlock, 0, st>>>(p, index.Current(), n, 0, bounds);
    for (uint32_t level = 0, levels = split_levels(n); level < levels; ++level) {
        if (level)
            bounds_kernel<<<blocks(n), kBlock, 0, st>>>(p, index.Current(), n, level, bounds);
        keys_kernel<<<blocks(n), kBlock, 0, st>>>(p, index.Current(), n, level, bounds,
                                                  keys.Current(), axis);
        e = cub::DeviceRadixSort::SortPairs(base + s.sort, s.sort_bytes, keys, index,
                                            static_cast<int>(n), 0, end_bit(level), st);
        if (e != cudaSuccess)
            return e;
    }
    order = {index.Current(), axis, bounds};
    return cudaPeekAtLastError();
}

void kd_box(uint32_t const bits[6], float lo[3], float hi[3]) noexcept {
    for (int a = 0; a < 3; ++a) {
        lo[a] = unordered(bits[a]);
        hi[a] = unordered(~bits[3 + a]);
    }
}

int kd_nodes(void const* from, KdOrder const& order, uint32_t n, void* to, void* stream) noexcept {
    nodes_kernel<<<blocks(n), kBlock, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<PhotonNode const*>(from), order.index, order.axis, n,
        static_cast<PhotonNode*>(to));
    return cudaPeekAtLastError();
}

int kd_rows(void const* from, uint32_t bytes, KdOrder const& order, uint32_t n, void* to,
            std::size_t pitch, void* stream) noexcept {
    auto const st = static_cast<cudaStream_t>(stream);
    auto* const t = static_cast<unsigned char*>(to);
    // By words where every row starts on one, as gather_deposits; a host's own array may not.
    if (bytes % 4 == 0 && pitch % 4 == 0 && reinterpret_cast<std::uintptr_t>(from) % 4 == 0)
        rows_kernel<uint32_t><<<blocks(n), kBlock, 0, st>>>(static_cast<uint32_t const*>(from),
                                                            bytes / 4, order.index, n, t, pitch);
    else
        rows_kernel<unsigned char><<<blocks(n), kBlock, 0, st>>>(
            static_cast<unsigned char const*>(from), bytes, order.index, n, t, pitch);
    return cudaPeekAtLastError();
}

int kd_reach(void* nodes, uint32_t n, void* stream) noexcept {
    for (uint32_t depth = split_levels(n) + 1; depth-- > 0;)
        reach_kernel<<<blocks(uint64_t{1} << depth), kBlock, 0,
                       static_cast<cudaStream_t>(stream)>>>(static_cast<PhotonNode*>(nodes), n,
                                                            depth);
    return cudaPeekAtLastError();
}

int kd_beam_boxes(void const* beams, KdOrder const& order, uint32_t n, Bounds3f* boxes,
                  void* stream) noexcept {
    return range_boxes(BeamBoxAt{static_cast<beam::Header const*>(beams), order.index}, n, boxes,
                       stream);
}

int kd_piece_boxes(Box const* pieces, KdOrder const& order, uint32_t n, Bounds3f* boxes,
                   void* stream) noexcept {
    return range_boxes(PieceBoxAt{pieces, order.index}, n, boxes, stream);
}

} // namespace detail
CSK_NAMESPACE_END
