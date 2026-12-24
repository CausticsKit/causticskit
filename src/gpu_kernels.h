// What the CUDA sources (.cu) of the library define for its C++ sources. A function that takes
// `stream` (a cudaStream_t) queues its work on that stream. An int result is a cudaError_t.
// A .cu includes this header but none of the host headers: device.h brings TBB, whose
// <immintrin.h> the nvcc of CUDA 12.0 cannot parse under GCC 12 (__builtin_ia32_ldtilecfg in
// amxtileintrin.h).
#pragma once

#include <causticskit/beam.h>
#include <causticskit/guide.h>
#include <causticskit/photon.h>

#include <cstddef>
#include <cstdint>
#include <cstring>

CSK_NAMESPACE_BEGIN
namespace detail {

inline constexpr uint32_t kBlock = 256;
constexpr uint32_t blocks(uint64_t n) noexcept {
    return static_cast<uint32_t>((n + kBlock - 1) / kBlock);
}

// cudaGetDeviceCount. A failed CUDA initialisation (no device or driver) cannot be consumed:
// every later CUDA call returns the same error.
int cuda_device_count(int& n) noexcept;

// The bits of a float, mapped to order as floats do (-0 below +0), as in CUB's radix sort.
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

// A box as six words that fall as the box grows: ordered(lo), then ~ordered(hi). All ones is
// the empty box.
struct BoxWords {
    uint32_t w[6];
};
CSK_HD constexpr BoxWords empty_box() {
    return {{~0u, ~0u, ~0u, ~0u, ~0u, ~0u}};
}
CSK_HD inline BoxWords box_words(Vec3f const& p) {
    BoxWords b;
    for (int a = 0; a < 3; ++a) {
        b.w[a] = ordered(p[a]);
        b.w[3 + a] = ~b.w[a];
    }
    return b;
}
// box_add grows a box by another. `b` is passed by value so that its loads precede the atomics,
// and the plain read skips an atomic that would change nothing. BoxMin joins two boxes.
#if defined(__CUDACC__)
__device__ inline void box_add(uint32_t* box, BoxWords b) {
    for (int k = 0; k < 6; ++k)
        if (b.w[k] < box[k])
            atomicMin(&box[k], b.w[k]);
}
struct BoxMin {
    __device__ BoxWords operator()(BoxWords a, BoxWords const& b) const {
        for (int k = 0; k < 6; ++k)
            a.w[k] = a.w[k] < b.w[k] ? a.w[k] : b.w[k];
        return a;
    }
};
#endif
template <class V> CSK_HD inline void box_bounds(uint32_t const box[6], V& lo, V& hi) {
    for (int a = 0; a < 3; ++a) {
        lo[a] = unordered(box[a]);
        hi[a] = unordered(~box[3 + a]);
    }
}

// An OptixAabb.
struct Box {
    float lo[3], hi[3];
};
// An OptixInstance (gpu_accel.cpp checks the layout).
struct alignas(16) Instance {
    float transform[12];
    uint32_t id, sbt_offset, mask, flags;
    uint64_t handle;
    uint32_t pad[2];
};

// The boxes of n > 0 deposits (PhotonHeaders): pos -+ radius, grown by the rounding slack of
// walk_ray and clamped to -+FLT_MAX (OptiX documents no infinite box). `boxes` may be `headers`.
int photon_boxes(void const* headers, uint32_t n, Box* boxes, void* stream) noexcept;
// The cut of n > 0 beam::Headers under f into pieces k widths long (beam_cut.h).
// cut_count: counts[i] = the pieces of beam i.
// piece_offsets: CUB's exclusive sum of n counts into `first`. Scratch null: only sets `bytes`.
// cut_write: the pieces of beam i and their boxes, from first[i]. The boxes are not clamped
//   (cskBeamMapBuild refuses a box past 1.844e18).
// cut_instances: as cut_write, but instead of a box, `proto` with the OBB of the piece
//   (beam_cut.h obb), masked out if beam::hit refuses the beam.
int cut_count(void const* beams, uint32_t n, beam::PixelFootprint f, float k, uint64_t* counts,
              void* stream) noexcept;
int piece_offsets(void* scratch, std::size_t& bytes, uint64_t const* counts, uint64_t* first,
                  uint32_t n, void* stream) noexcept;
int cut_write(void const* beams, uint32_t n, beam::PixelFootprint f, float k, uint64_t const* first,
              beam::GpuPiece* pieces, Box* boxes, void* stream) noexcept;
int cut_instances(void const* beams, uint32_t n, beam::PixelFootprint f, float k,
                  uint64_t const* first, beam::GpuPiece* pieces, Instance const& proto,
                  Instance* instances, void* stream) noexcept;
// The check of a device beam build: zeroes csk_reserved in n > 0 beam::Headers, and sets
// found[0] = 1 if cskBeamMapBuild would refuse a beam or a PhotonTime in `times` (may be null)
// is not finite.
int beam_check(void* beams, uint32_t n, beam::PixelFootprint f, void const* times, uint32_t* found,
               void* stream) noexcept;
// The check of a device build over n > 0 PhotonHeaders. A deposit's radius is `radius`, or its
// own if `radius` is negative. Sets found[0] = 1 for a NaN or negative radius, or a non-finite
// position or PhotonTime (`times` may be null). found[1] counts the timed deposits (h < 1). If
// `to` is not null, each header is written there with that radius and the library's fields 0.
int check_deposits(void const* headers, uint32_t n, float radius, void const* times, void* to,
                   uint32_t* found, void* stream) noexcept;

// The Knn radius stage (knn.h) over the n > 0 photons of m, whose root is read on the device
// from `root`. Each ball of m (`balls`) with an infinite radius takes the distance to the
// farthest of its N <= kKnnMost nearest photons, itself counted.
int knn_radii(PhotonMapView<unsigned char> const& m, PhotonBox const* root, uint32_t N, float cap2,
              PhotonBall* balls, void* stream) noexcept;

// time_widths is time_width of knn.h over the photons of m (m, root and balls as in knn_radii),
// from N = M + 1 neighbours (time_neighbours) and kept = Np + 1 <= kKnnMost. `times` take the
// widths, and `balls` the radii found or infinity. `radii` is scratch for m.n floats. Before it,
// time_radii sets each ball's radius to time_as_radius of its time.
int time_radii(PhotonTime const* times, uint32_t n, PhotonBall* balls, void* stream) noexcept;
int time_widths(PhotonMapView<unsigned char> const& m, PhotonBox const* root, uint32_t N,
                uint32_t kept, float cap2, PhotonBall* balls, PhotonTime* times, float* radii,
                void* stream) noexcept;

// What tree_order finds: the number of leaves, and the size of the first code's crowd (tree.h).
struct TreeFound {
    uint32_t leaves, crowd;
};
// A tree (tree.h) being built, as pointers into the scratch of tree_order: where the ordered
// items part (Parts), their indices, the first item of each leaf, the climb's words, and the root.
struct TreeOrder {
    uint64_t const* part = nullptr;
    uint32_t const* index = nullptr;
    uint32_t *first = nullptr, *climbed = nullptr;
    TreeFound* found = nullptr;
    PhotonBox* root = nullptr;
};
// The scratch that tree_order needs for n > 0 items, CUB's included.
int tree_order_bytes(uint32_t n, std::size_t& bytes) noexcept;
// For GpuTree (gpu_tree.h), over 0 < n <= kMaxItems PhotonHeaders or Boxes.
// tree_order: orders the items by the code of their positions or centres, into leaves of at
//   most `most`. With `twice`, after a call without it, also by the second code.
// tree_rows: copies the rows `from` (bytes > 0 each) to `to` in that order, `pitch` apart.
// tree_climb: builds the leaves - 1 nodes and the root over PhotonBalls in that order, or Boxes.
template <class Item>
int tree_order(Item const* items, uint32_t n, uint32_t most, bool twice, void* scratch,
               TreeOrder& o, void* stream) noexcept;
int tree_rows(void const* from, uint32_t bytes, TreeOrder const& o, uint32_t n, void* to,
              std::size_t pitch, void* stream) noexcept;
template <class Item>
int tree_climb(Item const* items, TreeOrder const& o, uint32_t n, uint32_t leaves,
               PhotonNode* nodes, void* stream) noexcept;
// photon_balls turns the PhotonHeaders of n > 0 deposits, in the tree's order, into the balls
// and host bits of a map, with `radius` or, if it is negative, each deposit's own radius.
// photon_headers is the reverse.
int photon_balls(void const* headers, TreeOrder const& o, uint32_t n, float radius,
                 PhotonBall* balls, uint16_t* host_bits, void* stream) noexcept;
int photon_headers(PhotonBall const* balls, uint16_t const* host_bits, uint32_t n, void* headers,
                   void* stream) noexcept;

// A built tree over Boxes, for a kernel to walk. An empty tree has an inverted root box.
struct BoxTree {
    PhotonNode const* nodes;
    PhotonBox root;
};

// The slots or the store of GPU deposits or beams (gpu_deposits.cu): headers (PhotonHeaders or
// beam::Headers), records, times if timed, and the stored flags of a photon store's slots.
struct DepositArrays {
    unsigned char* headers = nullptr;
    unsigned char* records = nullptr;
    PhotonTime* times = nullptr;
    uint8_t* stored = nullptr;
};

// The scratch that select_deposits needs for n slots.
int select_deposits_bytes(uint32_t n, std::size_t& bytes) noexcept;
// Writes to `index`, in slot order, the slots of [0, n), n > 0, of a photon store that are
// stored and finite, and their number to *kept.
int select_deposits(DepositArrays const& slots, uint32_t n, void* scratch, std::size_t bytes,
                    uint32_t* index, uint32_t* kept, void* stream) noexcept;
// The scratch that order_beams needs for n slots.
int order_beams_bytes(uint32_t n, std::size_t& bytes) noexcept;
// Sorts the slots [0, n), n > 0, of a beam store by key: the keys go to keys_out and the slots
// to `order` (`iota` holds 0 to n - 1). Then writes to `index`, in that order, the slots whose
// beams are finite, and their number to *kept.
int order_beams(DepositArrays const& slots, uint64_t const* keys, uint64_t* keys_out,
                uint32_t const* iota, uint32_t* order, uint32_t n, void* scratch, std::size_t bytes,
                uint32_t* index, uint32_t* kept, void* stream) noexcept;
// to[i] = i for i < n (n > 0).
int fill_iota(uint32_t* to, uint32_t n, void* stream) noexcept;
// Copies the slots index[0, n), n > 0, to the store at [at, at + n). The headers are
// beam::Headers if `beams`, else PhotonHeaders.
int gather_deposits(DepositArrays const& slots, bool beams, uint32_t const* index, uint32_t n,
                    DepositArrays const& store, uint32_t at, uint32_t record_bytes,
                    void* stream) noexcept;

// The queries of a find (CSKGpuQueries, strides resolved): [i] is the Query of x, r and time.
// No member initializers: it is part of a __constant__ launch param (PairParams).
struct QueryArrays {
    unsigned char const* x;
    unsigned char const* r;    // null: none (r = 0)
    unsigned char const* time; // null: none (time = -1)
    uint32_t x_stride, r_stride, time_stride;

    CSK_HD Query operator[](uint32_t i) const {
        float const* const p = reinterpret_cast<float const*>(x + std::size_t{i} * x_stride);
        Query q;
        q.x = {p[0], p[1], p[2]};
        if (r)
            q.r = *reinterpret_cast<float const*>(r + std::size_t{i} * r_stride);
        if (time)
            q.time = *reinterpret_cast<float const*>(time + std::size_t{i} * time_stride);
        return q;
    }
};

// Where a find appends its pairs. Pair k = (*count)++ is written only if k < capacity, so a
// larger count is the capacity that the batch needs. One atomic per pair: tested as cheap as one
// per warp.
struct PairSink {
    uint32_t* pairs;
    unsigned long long* count;
    uint64_t capacity;

#if defined(__CUDACC__)
    __device__ void add(uint32_t q, uint32_t i) const {
        unsigned long long const k = atomicAdd(count, 1ull);
        if (k < capacity) {
            pairs[2 * k] = q;
            pairs[2 * k + 1] = i;
        }
    }
#endif
};

// The pairs (csk::gather) of queries [first, first + n), n > 0, over the tree of a NONE map. If
// `order` is not null, thread j takes query first + order[j].
int find_pairs_walk(PhotonMapView<unsigned char> const& m, QueryArrays const& q, uint32_t first,
                    uint32_t const* order, uint32_t n, PairSink const& sink, void* stream) noexcept;
// morton_order finds the Morton order of queries [first, first + n), n > 0, as offsets from
// `first`, by their positions in the box of the finite positions; or of n > 0 pieces, by their
// middles. `order` then points into `scratch`, which holds morton_order_bytes(n) bytes.
int morton_order_bytes(uint32_t n, std::size_t& bytes) noexcept;
int morton_order(QueryArrays const& q, uint32_t first, uint32_t n, void* scratch,
                 uint32_t const*& order, void* stream) noexcept;
int morton_order(beam::GpuPiece const* pieces, uint32_t n, void* scratch, uint32_t const*& order,
                 void* stream) noexcept;
// The segments of a ray find (CSKGpuRayQueries, stride resolved). Plain fields, as QueryArrays.
struct RayArrays {
    unsigned char const* queries; // CSKRayQuery, `stride` bytes apart
    uint32_t stride;

    // Segment i: the eleven floats of a CSKRayQuery (csk::RayQuery's layout, causticskit.hpp).
    CSK_HD RayQuery operator[](uint32_t i) const {
        float const* const f = reinterpret_cast<float const*>(queries + std::size_t{i} * stride);
        RayQuery q;
        q.o = {f[0], f[1], f[2]};
        q.d = {f[3], f[4], f[5]};
        q.t0 = f[6];
        q.t1 = f[7];
        q.r0 = f[8];
        q.dr = f[9];
        q.time = f[10];
        return q;
    }
};

// The pairs (csk::gather_ray, Uniform kernel) of segments [first, first + n), n > 0, over the
// tree of a NONE map.
int find_ray_pairs_walk(PhotonMapView<unsigned char> const& m, RayArrays const& q, uint32_t first,
                        uint32_t n, PairSink const& sink, void* stream) noexcept;
// The boxes of queries [first, first + n), n > 0: x -+ r, clamped as in photon_boxes, or a point
// box at the origin if gather finds nothing (r not finite and > 0, or x not finite).
int query_boxes(QueryArrays const& q, uint32_t first, uint32_t n, Box* boxes,
                void* stream) noexcept;

// The table and the learning state of a Pairs guide on a GPU device (cskGuideUpdate): n cells,
// `cells` per pair, in nv rows of nu.
struct GuideFold {
    uint64_t* feedback; // 2n: the cells of the surface channel, then of the beam channel
    double* seen;       // 2n, laid out as feedback: the visibility of every pass [CK20 eq. 6]
    double* sums;       // 3: the maximum of each channel, then the sum of the visibility
    float *func, *cdf, *row_int, *marg_cdf, *marg_int;
    guide::Pair const* pairs;
    uint32_t n, cells, nu, nv;
};
// The fold of CpuGuide with t (guiding.cpp), in the same arithmetic per cell: adds the feedback
// to `seen` and zeroes it, blends the table's func [CK20 eq. 7] and builds the CDFs. With
// scratch null it only sets `bytes`. The scratch is aligned as a double.
int guide_fold(GuideFold const& f, float t, void* scratch, std::size_t& bytes,
               void* stream) noexcept;

} // namespace detail
CSK_NAMESPACE_END
