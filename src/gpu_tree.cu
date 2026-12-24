// Builds trees (tree.h) on the device, so that the deposits of a pass need not leave it, and the
// Morton order of a find's queries or of a beam map's pieces.
#include <algorithm>
#include <cub/block/block_reduce.cuh>
#include <cub/device/device_merge_sort.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_select.cuh>
#include <cuda_runtime_api.h>
#include <thrust/iterator/counting_iterator.h>
#include <utility>

#include "beam_cut.h"
#include "gpu_kernels.h"
#include "knn.h"
#include "tree.h"

CSK_NAMESPACE_BEGIN
namespace detail {
namespace {

// The position of item i: a deposit, the centre of a box, or a find's query.
struct DepositAt {
    PhotonHeader const* headers;
    __device__ Vec3f operator()(uint32_t i) const { return headers[i].pos; }
};
struct CentreAt {
    Box const* boxes;
    __device__ Vec3f operator()(uint32_t i) const {
        Box const& b = boxes[i];
        return Vec3f{b.lo[0] + b.hi[0], b.lo[1] + b.hi[1], b.lo[2] + b.hi[2]} * 0.5f;
    }
};
struct QueryAt {
    QueryArrays queries;
    uint32_t first;
    __device__ Vec3f operator()(uint32_t i) const { return queries[first + i].x; }
};
struct PieceAt { // the middle of a beam map's piece
    beam::GpuPiece const* pieces;
    __device__ Vec3f operator()(uint32_t i) const {
        PieceEnds const e = ends(pieces[i].header, pieces[i].piece);
        return (e.a + e.c) * 0.5f;
    }
};
DepositAt at(PhotonHeader const* headers) {
    return {headers};
}
CentreAt at(Box const* boxes) {
    return {boxes};
}

// The box of the finite positions. Each block reduces its threads, then updates the box atomically.
template <class At> __global__ void box_kernel(At at, uint32_t n, uint32_t* box) {
    using Reduce = cub::BlockReduce<BoxWords, kBlock>;
    __shared__ typename Reduce::TempStorage tmp;
    uint32_t const i = blockIdx.x * blockDim.x + threadIdx.x;
    BoxWords b = empty_box();
    if (i < n) {
        Vec3f const x = at(i);
        if (finite(x))
            b = box_words(x);
    }
    b = Reduce(tmp).Reduce(b, BoxMin{});
    if (threadIdx.x == 0)
        box_add(box, b);
}

// The bits of a code: the highest bits of a 63-bit Morton code that a Key holds, three per level.
template <class Key> constexpr int kBits = sizeof(Key) == 8 ? 63 : 30;

__device__ Morton morton_of(uint32_t const* box) {
    Bounds3f b;
    box_bounds(box, b.lo, b.hi);
    return Morton(b);
}

// The start of a tree's scratch: the boxes (box_words) of all positions and of the positions in
// the crowd, and what the build finds.
struct Head {
    PhotonBox root;
    uint32_t box[2][6];
    TreeFound found;

    __device__ uint64_t code(Vec3f x) const { return morton_of(box[0])(x); }
    __device__ uint64_t second(Vec3f x) const {
        return morton_of(box[0]).within(x, morton_of(box[1]));
    }
};

// Writes the codes of the items, or their second codes, in the order of `index`. With `start`,
// `index` is first set to the items' own order.
template <class At, class Key>
__global__ void codes_kernel(At at, uint32_t n, Head const* head, bool second, bool start,
                             Key* code, uint32_t* index) {
    uint32_t const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    if (start)
        index[i] = i;
    Vec3f const x = at(index[i]);
    code[i] = static_cast<Key>((second ? head->second(x) : head->code(x)) >> (63 - kBits<Key>));
}

// Finds where the sorted items part (Parts). With `twice` the items are also sorted by their
// second codes. Without it, the kernel also counts and boxes the crowd.
template <class At>
__global__ void parts_kernel(At at, uint32_t n, bool twice, uint64_t const* code,
                             uint32_t const* index, uint64_t* parts, Head* head) {
    uint32_t const j = blockIdx.x * blockDim.x + threadIdx.x;
    bool const one = !twice && j < n && crowded(code, n, j);
    if (one)
        box_add(head->box[1], box_words(at(index[j])));
    uint32_t const crowd = __syncthreads_count(one);
    if (threadIdx.x == 0 && crowd)
        atomicAdd(&head->found.crowd, crowd);
    if (j + 1 >= n)
        return;
    uint64_t second = 0;
    if (twice && code[j] == code[j + 1])
        second = head->second(at(index[j])) ^ head->second(at(index[j + 1]));
    parts[j] = parting(code[j] ^ code[j + 1], second, j);
}

struct StartsLeaf {
    Parts items;
    uint32_t most;
    __device__ bool operator()(uint32_t i) const { return items.starts_leaf(i, most); }
};

// The scratch to order n items by Keys, as byte offsets: the Head, two buffers of codes and two
// of indices for the passes of the sort, and CUB's scratch.
struct Scratch {
    std::size_t code[2], index[2], cub, cub_bytes, bytes;
};

template <class Key> struct Sorted {
    Scratch at;
    cub::DoubleBuffer<Key> code;
    cub::DoubleBuffer<uint32_t> index;
};

struct Less {
    template <class Key> __device__ bool operator()(Key a, Key b) const { return a < b; }
};

// The stable sort by CUB of the n codes of s with their indices. Up to kMergeSort items a merge
// sort tested faster than the radix sort (no source). With `scratch` null, only sets `bytes`.
constexpr uint32_t kMergeSort = 1u << 17;
template <class Key>
cudaError_t sort_codes(void* scratch, std::size_t& bytes, uint32_t n, Sorted<Key>& s,
                       cudaStream_t stream) {
    if (n <= kMergeSort)
        return cub::DeviceMergeSort::StableSortPairs(scratch, bytes, s.code.Current(),
                                                     s.index.Current(), static_cast<int>(n), Less{},
                                                     stream);
    return cub::DeviceRadixSort::SortPairs(scratch, bytes, s.code, s.index, static_cast<int>(n), 0,
                                           kBits<Key>, stream);
}

cudaError_t select_leaves(void* scratch, std::size_t& bytes, StartsLeaf const& starts, uint32_t n,
                          uint32_t* first, uint32_t* leaves, cudaStream_t stream) {
    return cub::DeviceSelect::If(scratch, bytes, thrust::counting_iterator<uint32_t>(0), first,
                                 leaves, static_cast<int>(n), starts, stream);
}

template <class Key> cudaError_t scratch_of(uint32_t n, Scratch& s) {
    Sorted<Key> none;
    std::size_t sort = 0, select = 0;
    cudaError_t e = sort_codes(nullptr, sort, n, none, nullptr);
    if (e == cudaSuccess)
        e = select_leaves(nullptr, select, {}, n, nullptr, nullptr, nullptr);
    s.bytes = 0;
    auto const take = [&](std::size_t bytes) {
        return std::exchange(s.bytes, s.bytes + (bytes + 15) / 16 * 16);
    };
    take(sizeof(Head));
    for (int b = 0; b < 2; ++b) {
        s.code[b] = take(n * sizeof(Key));
        s.index[b] = take(n * sizeof(uint32_t));
    }
    s.cub_bytes = std::max(sort, select);
    s.cub = take(s.cub_bytes);
    return e;
}

// Queues the sort of the n items by their codes. With `twice`, after a call without it, items
// with equal codes are also ordered by their second codes.
template <class At, class Key>
cudaError_t sort(At at, uint32_t n, bool twice, void* scratch, Sorted<Key>& s,
                 cudaStream_t stream) {
    cudaError_t e = scratch_of<Key>(n, s.at);
    auto* const base = static_cast<unsigned char*>(scratch);
    auto* const head = static_cast<Head*>(scratch);
    if (e == cudaSuccess && !twice) {
        e = cudaMemsetAsync(head->box, 0xFF, sizeof(Head::box), stream);
        if (e == cudaSuccess)
            e = cudaMemsetAsync(&head->found, 0, sizeof(Head::found), stream);
        box_kernel<<<blocks(n), kBlock, 0, stream>>>(at, n, head->box[0]);
    }
    s.code = {reinterpret_cast<Key*>(base + s.at.code[0]),
              reinterpret_cast<Key*>(base + s.at.code[1])};
    s.index = {reinterpret_cast<uint32_t*>(base + s.at.index[0]),
               reinterpret_cast<uint32_t*>(base + s.at.index[1])};
    std::size_t bytes = s.at.cub_bytes;
    for (int b = twice; b >= 0 && e == cudaSuccess; --b) { // stable, so the second code first
        codes_kernel<<<blocks(n), kBlock, 0, stream>>>(at, n, head, b == 1, b == twice,
                                                       s.code.Current(), s.index.Current());
        e = sort_codes(base + s.at.cub, bytes, n, s, stream);
    }
    return e != cudaSuccess ? e : cudaPeekAtLastError();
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

__global__ void balls_kernel(PhotonHeader const* headers, uint32_t const* index, uint32_t n,
                             float radius, PhotonBall* balls, uint16_t* host_bits) {
    uint32_t const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    PhotonHeader const h = headers[index[i]];
    balls[i] = {h.pos, radius >= 0.0f ? radius : h.radius};
    host_bits[i] = h.host_bits;
}

__global__ void headers_kernel(PhotonBall const* balls, uint16_t const* host_bits, uint32_t n,
                               PhotonHeader* headers) {
    uint32_t const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        headers[i] = {balls[i].pos, balls[i].radius, {}, host_bits[i]};
}

// The bounds of item i: a photon ball (box_of) in tree order, or a box in the caller's order.
struct BallOf {
    PhotonBall const* balls;
    __device__ PhotonBox operator()(uint32_t i) const { return box_of(balls[i]); }
};
struct BoxOf {
    Box const* boxes;
    uint32_t const* index;
    __device__ PhotonBox operator()(uint32_t i) const {
        Box const b = boxes[index[i]];
        return {{b.lo[0], b.lo[1], b.lo[2]}, 0.0f, {b.hi[0], b.hi[1], b.hi[2]}};
    }
};
BallOf of(PhotonBall const* balls, TreeOrder const&) {
    return {balls};
}
BoxOf of(Box const* boxes, TreeOrder const& o) {
    return {boxes, o.index};
}

template <class Of> __global__ void climb_kernel(Tree tree, Of of, uint32_t* climbed) {
    uint32_t const l = blockIdx.x * blockDim.x + threadIdx.x;
    if (l >= tree.m)
        return;
    tree.climb(l, of, [climbed](uint32_t j, uint32_t x) {
        __threadfence();
        uint32_t const there = atomicExch(&climbed[j], x);
        __threadfence();
        return there;
    });
}

} // namespace

int tree_order_bytes(uint32_t n, std::size_t& bytes) noexcept {
    Scratch s;
    cudaError_t const e = scratch_of<uint64_t>(n, s);
    bytes = s.bytes;
    return e;
}

template <class Item>
int tree_order(Item const* items, uint32_t n, uint32_t most, bool twice, void* scratch,
               TreeOrder& o, void* stream) noexcept {
    auto const st = static_cast<cudaStream_t>(stream);
    Sorted<uint64_t> s;
    cudaError_t const e = sort(at(items), n, twice, scratch, s, st);
    if (e != cudaSuccess)
        return e;
    auto* const head = static_cast<Head*>(scratch);
    uint64_t *const code = s.code.Current(), *const parts = s.code.Alternate();
    parts_kernel<<<blocks(n), kBlock, 0, st>>>(at(items), n, twice, code, s.index.Current(), parts,
                                               head);
    auto* const spare = reinterpret_cast<uint32_t*>(code); // two words per item
    o = {parts, s.index.Current(), spare, spare + n, &head->found, &head->root};
    std::size_t bytes = s.at.cub_bytes;
    return select_leaves(static_cast<unsigned char*>(scratch) + s.at.cub, bytes, {{parts, n}, most},
                         n, o.first, &o.found->leaves, st);
}
template int tree_order(PhotonHeader const*, uint32_t, uint32_t, bool, void*, TreeOrder&,
                        void*) noexcept;
template int tree_order(Box const*, uint32_t, uint32_t, bool, void*, TreeOrder&, void*) noexcept;

int tree_rows(void const* from, uint32_t bytes, TreeOrder const& o, uint32_t n, void* to,
              std::size_t pitch, void* stream) noexcept {
    auto const st = static_cast<cudaStream_t>(stream);
    auto* const t = static_cast<unsigned char*>(to);
    // Copies by 4-byte words if every row starts on one. An array of the host may not be aligned.
    if (bytes % 4 == 0 && pitch % 4 == 0 && reinterpret_cast<std::uintptr_t>(from) % 4 == 0)
        rows_kernel<uint32_t><<<blocks(n), kBlock, 0, st>>>(static_cast<uint32_t const*>(from),
                                                            bytes / 4, o.index, n, t, pitch);
    else
        rows_kernel<unsigned char><<<blocks(n), kBlock, 0, st>>>(
            static_cast<unsigned char const*>(from), bytes, o.index, n, t, pitch);
    return cudaPeekAtLastError();
}

template <class Item>
int tree_climb(Item const* items, TreeOrder const& o, uint32_t n, uint32_t leaves,
               PhotonNode* nodes, void* stream) noexcept {
    auto const st = static_cast<cudaStream_t>(stream);
    cudaError_t const e = cudaMemsetAsync(o.climbed, 0, leaves * sizeof(*o.climbed), st);
    if (e != cudaSuccess)
        return e;
    climb_kernel<<<blocks(leaves), kBlock, 0, st>>>(
        Tree{{o.part, n}, o.first, leaves, nodes, o.root}, of(items, o), o.climbed);
    return cudaPeekAtLastError();
}
template int tree_climb(PhotonBall const*, TreeOrder const&, uint32_t, uint32_t, PhotonNode*,
                        void*) noexcept;
template int tree_climb(Box const*, TreeOrder const&, uint32_t, uint32_t, PhotonNode*,
                        void*) noexcept;

int photon_balls(void const* headers, TreeOrder const& o, uint32_t n, float radius,
                 PhotonBall* balls, uint16_t* host_bits, void* stream) noexcept {
    balls_kernel<<<blocks(n), kBlock, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<PhotonHeader const*>(headers), o.index, n, radius, balls, host_bits);
    return cudaPeekAtLastError();
}

int photon_headers(PhotonBall const* balls, uint16_t const* host_bits, uint32_t n, void* headers,
                   void* stream) noexcept {
    headers_kernel<<<blocks(n), kBlock, 0, static_cast<cudaStream_t>(stream)>>>(
        balls, host_bits, n, static_cast<PhotonHeader*>(headers));
    return cudaPeekAtLastError();
}

int morton_order_bytes(uint32_t n, std::size_t& bytes) noexcept {
    Scratch s;
    cudaError_t const e = scratch_of<uint32_t>(n, s);
    bytes = s.bytes;
    return e;
}

int morton_order(QueryArrays const& q, uint32_t first, uint32_t n, void* scratch,
                 uint32_t const*& order, void* stream) noexcept {
    Sorted<uint32_t> s;
    cudaError_t const e =
        sort(QueryAt{q, first}, n, false, scratch, s, static_cast<cudaStream_t>(stream));
    order = s.index.Current();
    return e;
}

int morton_order(beam::GpuPiece const* pieces, uint32_t n, void* scratch, uint32_t const*& order,
                 void* stream) noexcept {
    Sorted<uint32_t> s;
    cudaError_t const e =
        sort(PieceAt{pieces}, n, false, scratch, s, static_cast<cudaStream_t>(stream));
    order = s.index.Current();
    return e;
}

} // namespace detail
CSK_NAMESPACE_END
