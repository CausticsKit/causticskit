// What the runtime's CUDA sources define, for its C++ sources. A .cu includes this, CUDA's and
// the library's public headers, never the runtime's host headers: ../device.h brings TBB, whose
// <immintrin.h> CUDA 12.0's nvcc cannot parse under GCC 12 (__builtin_ia32_ldtilecfg in
// amxtileintrin.h).
#pragma once

#include <causticskit/beam.h>
#include <causticskit/guide.h>
#include <causticskit/photon.h>

#include <cstddef>
#include <cstdint>

CSK_NAMESPACE_BEGIN
namespace detail {

// A launch's 256-thread blocks over n threads.
inline constexpr uint32_t kBlock = 256;
constexpr uint32_t blocks(uint64_t n) noexcept {
    return static_cast<uint32_t>((n + kBlock - 1) / kBlock);
}

// cudaGetDeviceCount's result (a cudaError_t). A failed initialization (no device or driver,
// or ASan's protected shadow gap) cannot be consumed: every later CUDA call returns it.
int cuda_device_count(int& n) noexcept;

// An OptixAabb.
struct Box {
    float lo[3], hi[3];
};

// Queues the boxes of n > 0 deposits' balls (PhotonNodes) on `stream` (a cudaStream_t): pos -+
// radius, clamped to -+FLT_MAX where it overflows, as an infinite radius's does (OptiX documents
// no infinite box); `boxes` may be `nodes`, each box over its node. The launch's cudaError_t.
int photon_boxes(void const* nodes, uint32_t n, Box* boxes, void* stream) noexcept;
// The cut of n > 0 beam::Headers under f into pieces k widths long (beam_cut.h), queued on
// `stream`: cut_count sets counts[i] to beam i's pieces; piece_offsets, CUB's exclusive sum of
// n counts into `first` (with scratch null, its scratch's bytes), finds where each begins; and
// cut_write writes beam i's pieces and their boxes, unclamped (cskBeamMapBuild refuses a box
// past 1.844e18), from first[i]. The launch's cudaError_t.
int cut_count(void const* beams, uint32_t n, beam::PixelFootprint f, float k, uint64_t* counts,
              void* stream) noexcept;
int piece_offsets(void* scratch, std::size_t& bytes, uint64_t const* counts, uint64_t* first,
                  uint32_t n, void* stream) noexcept;
int cut_write(void const* beams, uint32_t n, beam::PixelFootprint f, float k, uint64_t const* first,
              beam::GpuPiece* pieces, Box* boxes, void* stream) noexcept;
// Queues a device beam build's check of n > 0 beam::Headers under f on `stream`: their
// csk_reserved zeroed; found[0] = 1 where cskBeamMapBuild refuses one or, of the PhotonTimes
// `times` if not null, a time is not finite, and found[1] counts the timed (h < 1). The
// launch's cudaError_t.
int beam_check(void* beams, uint32_t n, beam::PixelFootprint f, void const* times, uint32_t* found,
               void* stream) noexcept;
// Queues n > 0 beams' midpoints, or boxes' centres, as PhotonNodes into `nodes` on `stream`, for
// their kd order. The launch's cudaError_t.
int beam_nodes(void const* beams, uint32_t n, void* nodes, void* stream) noexcept;
int box_nodes(Box const* boxes, uint32_t n, void* nodes, void* stream) noexcept;
// Queues a device build's radii for n > 0 deposits' PhotonNodes on `stream`: `radius` for each
// (Global's) or, if it is negative, each one's own (Deposited's), and their reserved fields
// zeroed; found[0] = 1 where a radius is NaN or negative or a position or, of the PhotonTimes
// `times` if not null, a time is not finite, and found[1] counts the timed (h < 1). The
// launch's cudaError_t.
int deposit_radii(void* nodes, uint32_t n, float radius, void const* times, uint32_t* found,
                  void* stream) noexcept;

// Queues the Knn radius stage (knn.h) over n > 0 nodes in kd order on `stream`: node i's radius,
// of its N <= kKnnHeap nearest, itself counted, goes to the float `stride` bytes after the one
// before, from `radii`; they may be the nodes' own, which the search does not read. Where
// `skip` and skip[i], radius i is not written. The launch's cudaError_t.
int knn_radii(void const* nodes, uint32_t n, uint32_t N, float cap2, float* radii,
              std::size_t stride, unsigned char const* skip, void* stream) noexcept;

// time_widths' threads for n > 0 nodes on the current device, a quarter of as many as it runs
// at once rounded up to whole blocks of 128 an SM, at most n rounded up to 128; and the bytes of
// their heaps of N and kept (a cudaError_t).
int time_width_heaps(uint32_t n, uint32_t N, uint32_t kept, uint32_t& threads,
                     std::size_t& bytes) noexcept;
// Queues knn.h's time_width over n > 0 nodes in kd order on `stream`, in that many threads:
// `in`, their times, is not written, `out` takes them with their widths, from N = M + 1
// neighbours (time_neighbours) and kept = Np + 1, and set[i] whether node i's width set its
// radius (knn_radii's skip). The launch's cudaError_t.
int time_widths(void* nodes, uint32_t n, void const* in, void* out, unsigned char* set, uint32_t N,
                uint32_t kept, float cap2, void* heaps, uint32_t threads, void* stream) noexcept;

// beam_widths' threads for n > 0 beams, as time_width_heaps', and the bytes of their heaps of M
// and kept (a cudaError_t).
int beam_width_heaps(uint32_t n, uint32_t M, uint32_t kept, uint32_t& threads,
                     std::size_t& bytes) noexcept;
// Queues beam_widths.h's beam_time_width over n > 0 beams on `stream`, in that many threads, by
// their kd order's index (kd_order of beam_nodes) and its boxes (kd_beam_boxes): `in`, their
// times, is not written, and `out` takes them with their widths, from M neighbours
// (time_neighbours - 1) and kept = Np + 1. The launch's cudaError_t.
int beam_widths(void const* beams, uint32_t const* index, Bounds3f const* boxes, uint32_t n,
                void const* in, void* out, uint32_t M, uint32_t kept, float max_radius, void* heaps,
                uint32_t threads, void* stream) noexcept;
// A kd order of deposits (gpu_kd.cu), in kd_order's scratch: the deposit of each node, each node's
// split axis, and the bits of the deposits' box (kd_box).
struct KdOrder {
    uint32_t const* index = nullptr;
    uint8_t const* axis = nullptr;
    uint32_t const* box = nullptr;
};
// kd_order's scratch for n > 0 deposits, from CUB too (a cudaError_t).
int kd_order_bytes(uint32_t n, std::size_t& bytes) noexcept;
// Queues on `stream` the kd order of n > 0 deposits' PhotonNodes, their positions finite:
// photon_map.cpp's tree, where equal coordinates may sit either side of a median. A cudaError_t.
int kd_order(void const* nodes, uint32_t n, void* scratch, KdOrder& order, void* stream) noexcept;
// The box whose six words a finished kd_order left at KdOrder::box, copied to the host.
void kd_box(uint32_t const bits[6], float lo[3], float hi[3]) noexcept;
// Queues the n nodes in that order into `to`, each with its axis.
int kd_nodes(void const* from, KdOrder const& order, uint32_t n, void* to, void* stream) noexcept;
// Queues n packed rows of `bytes` > 0 in that order into rows `pitch` apart.
int kd_rows(void const* from, uint32_t bytes, KdOrder const& order, uint32_t n, void* to,
            std::size_t pitch, void* stream) noexcept;
// Queues reach (photon_map.cpp reach_range) over n > 0 nodes in kd order, their radii set.
int kd_reach(void* nodes, uint32_t n, void* stream) noexcept;
// Queues the boxes of the beams' tree in their kd order into n boxes, a range's at its middle
// (beam_widths.h range_walk).
int kd_beam_boxes(void const* beams, KdOrder const& order, uint32_t n, Bounds3f* boxes,
                  void* stream) noexcept;
// As kd_beam_boxes, of n pieces' boxes (cut_write's) in their kd order.
int kd_piece_boxes(Box const* pieces, KdOrder const& order, uint32_t n, Bounds3f* boxes,
                   void* stream) noexcept;
// A GPU deposits' or beams' slots or store (gpu_deposits.cu): headers (PhotonNodes or
// beam::Headers), records of record_bytes, times if timed, and a photon store's slots' flags.
struct DepositArrays {
    unsigned char* headers = nullptr;
    unsigned char* records = nullptr;
    PhotonTime* times = nullptr;
    uint8_t* stored = nullptr;
};

// select_deposits' scratch for n slots, from CUB (a cudaError_t).
int select_deposits_bytes(uint32_t n, std::size_t& bytes) noexcept;
// Queues on `stream` the indices of a photon store's slots of [0, n > 0) that are stored and
// finite into index, in slot order, and their number into *kept (a cudaError_t).
int select_deposits(DepositArrays const& slots, uint32_t n, void* scratch, std::size_t bytes,
                    uint32_t* index, uint32_t* kept, void* stream) noexcept;
// order_beams' scratch for n slots, CUB's sort's or select's (a cudaError_t).
int order_beams_bytes(uint32_t n, std::size_t& bytes) noexcept;
// Queues on `stream` the sort of a beam store's slots [0, n > 0) by their keys (into keys_out,
// their slots into `order`, from iota's 0 to n - 1), then the slots in that order whose beams
// are finite into index, and their number into *kept (a cudaError_t).
int order_beams(DepositArrays const& slots, uint64_t const* keys, uint64_t* keys_out,
                uint32_t const* iota, uint32_t* order, uint32_t n, void* scratch, std::size_t bytes,
                uint32_t* index, uint32_t* kept, void* stream) noexcept;
// Queues to[i] = i for i < n (n > 0).
int fill_iota(uint32_t* to, uint32_t n, void* stream) noexcept;
// Queues the copy of the slots index[0, n > 0) to the store's [at, at + n), their headers
// beam::Header with `beams`, else PhotonNode.
int gather_deposits(DepositArrays const& slots, bool beams, uint32_t const* index, uint32_t n,
                    DepositArrays const& store, uint32_t at, uint32_t record_bytes,
                    void* stream) noexcept;

// A find's queries (CSKGpuQueries, its strides resolved), each the Query of its x, r and time.
// No member initializers, as a __constant__ launch param's members (PairParams).
struct QueryArrays {
    unsigned char const* x;
    unsigned char const* r;    // null: none (0)
    unsigned char const* time; // null: none (-1)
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

// Where a find appends its pairs: pair k = (*count)++ is written where k < capacity, so the
// count past it is the buffer a batch needs (one atomic a pair, as cheap as a warp's aggregated
// one).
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

// Queues on `stream` the pairs of queries [first, first + n), n > 0, over a NONE map's kd walk
// (csk::gather). A cudaError_t.
int find_pairs_kd(PhotonMapView<unsigned char> const& m, QueryArrays const& q, uint32_t first,
                  uint32_t n, PairSink const& sink, void* stream) noexcept;
// Queues on `stream` the boxes of queries [first, first + n), n > 0: x -+ r as photon_boxes', or
// a point box at the origin where gather finds nothing (r not > 0 and finite, or x not finite).
int query_boxes(QueryArrays const& q, uint32_t first, uint32_t n, Box* boxes,
                void* stream) noexcept;

// A Pairs guide's table and learning on a GPU device (cskGuideUpdate): n cells, `cells` a
// pair, in nv rows of nu.
struct GuideFold {
    uint64_t* feedback; // 2n: the surface channel's cells, then the beam's
    double* seen;       // 2n, as feedback: every pass's visibility [CK20 eq. 6]
    double* sums;       // 3: each channel's maximum, then the visibility's sum
    float *func, *cdf, *row_int, *marg_cdf, *marg_int;
    guide::Pair const* pairs;
    uint32_t n, cells, nu, nv;
};
// Queues on `stream` CpuGuide's fold with t (guiding.cpp), each cell's arithmetic the CPU's:
// the feedback added to `seen` and zeroed, the table's func eq. 7's blend, and its CDFs. With
// scratch null, only the scratch's bytes, CUB's or the marginal's block totals, at a double's
// alignment. A cudaError_t.
int guide_fold(GuideFold const& f, float t, void* scratch, std::size_t& bytes,
               void* stream) noexcept;

} // namespace detail
CSK_NAMESPACE_END
