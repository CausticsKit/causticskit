// The kernels of the finds and the pick under NONE: per query, csk::gather, csk::gather_ray, a
// walk of the tree over a beam map's pieces, or csk::pick. Also the second search of a window
// find, the query boxes of a PerQuery find, and the store of the OptiX launch params.
#include <cfloat>
#include <cub/device/device_select.cuh>
#include <cuda_runtime_api.h>

#include "beam_cut.h"
#include "gpu_pairs_module.h"

CSK_NAMESPACE_BEGIN
namespace detail {
namespace {

__global__ void pairs_kernel(PhotonMapView<unsigned char> m, QueryArrays q, uint32_t first,
                             uint32_t const* order, uint32_t n, PairSink sink) {
    uint32_t const j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n)
        return;
    uint32_t const i = first + (order ? order[j] : j);
    gather(m, q[i], Kernel::Uniform, [&](uint32_t d, float) { sink.add(i, d); });
}

__global__ void ray_pairs_kernel(PhotonMapView<unsigned char> m, RayArrays q, uint32_t first,
                                 uint32_t n, PairSink sink) {
    uint32_t const j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n)
        return;
    uint32_t const i = first + j;
    gather_ray(m, q[i], Kernel::Uniform, [&](uint32_t d, float, float) { sink.add(i, d); });
}

__global__ void query_boxes_kernel(QueryArrays q, uint32_t first, uint32_t n, Box* boxes) {
    uint32_t const j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n)
        return;
    Query const query = q[first + j];
    bool const ok = query.r > 0.0f && is_finite(query.r) && finite(query.x);
    float const r = ok ? query.r : 0.0f;
    Box b;
    for (int a = 0; a < 3; ++a) {
        float const x = ok ? query.x[a] : 0.0f;
        b.lo[a] = fmaxf(x - r, -FLT_MAX);
        b.hi[a] = fminf(x + r, FLT_MAX);
    }
    boxes[j] = b;
}

// The pairs of query i: tests every piece whose box the window enters, as the intersection
// program of the OptiX module does. Marks the window if it passes b.cap tests.
__global__ void beam_pairs_kernel(BeamFind b, BoxTree tree, uint32_t first, uint32_t n,
                                  PairSink sink) {
    uint32_t const j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n)
        return;
    uint32_t const i = first + j;
    beam::Query const q = b.query(i);
    float const t_max = fminf(q.t_far, FLT_MAX);
    if (!beam::valid(q) || !(q.t_near <= t_max))
        return;
    Vec3f const inv{1.0f / q.dir.x, 1.0f / q.dir.y, 1.0f / q.dir.z};
    unsigned long long const from = counted(sink);
    uint32_t tests = 0;
    walk(
        tree.nodes, tree.root,
        [&](PhotonBox const& box) {
            return tests <= b.cap && slab(q.origin, inv, box.lo, box.hi, q.t_near, t_max);
        },
        [&](uint32_t p) {
            beam::Hit h;
            if (++tests <= b.cap && b.hit(p, q, h))
                sink.add(i, b.pieces[p].piece.beam);
        });
    if (tests > b.cap)
        mark(b, sink, j, from);
}

__global__ void beam_reach_kernel(beam::Header const* beams, uint32_t n, beam::PixelFootprint f,
                                  BeamReach* r) {
    uint32_t const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    beam::Header const b = beams[i];
    Bounds3f const x = beam::bounds(b, f);
    // The width is >= 0 (cskBeamMapBuild checks it) and fabsf turns a -0 into 0, so the bits of
    // the width order as the width does.
    uint32_t const w = __float_as_uint(
        fabsf(fmaxf(beam::width(b, f, b.p0, 0.0f), beam::width(b, f, b.p1, length(b.p1 - b.p0)))));
    box_add(r->box, BoxMin{}(box_words(x.lo), box_words(x.hi)));
    if (w > r->width)
        atomicMax(&r->width, w);
}

// Window i clipped to the box of the reach, as a beam of the width of the reach that starts at
// t_a: s along the beam is t = t_a + s (dir is a unit vector). `pad` grows the boxes of its pieces
// by 64 ulps of the largest coordinate, for the rounding of the camera point that beam::hit
// tests. window_beam is false for a window that the find skips or that misses the box.
struct WindowBeam {
    beam::Header h;
    float t_a, pad;
};
__device__ bool window_beam(BeamFind const& b, BeamReach const& r, uint32_t i, WindowBeam& w) {
    beam::Query const q = b.query(i);
    float t_b = fminf(q.t_far, FLT_MAX);
    w.t_a = q.t_near;
    if (!beam::valid(q) || !(w.t_a <= t_b))
        return false;
    Vec3f lo, hi;
    box_bounds(r.box, lo, hi);
    float most = 0.0f;
    for (int a = 0; a < 3; ++a)
        most = fmaxf(most, fmaxf(fmaxf(fabsf(lo[a]), fabsf(hi[a])), fabsf(q.origin[a])));
    w.pad = 64.0f * FLT_EPSILON * most;
    Vec3f const inv{1.0f / q.dir.x, 1.0f / q.dir.y, 1.0f / q.dir.z};
    if (!slab_clip(q.origin, inv, lo - Vec3f(w.pad), hi + Vec3f(w.pad), w.t_a, t_b))
        return false;
    w.h = {q.origin + q.dir * w.t_a, q.origin + q.dir * t_b, __uint_as_float(r.width), 0, 0, 0.0f};
    return true;
}

__global__ void window_count_kernel(BeamFind b, BeamReach const* r, uint32_t first, uint32_t n,
                                    uint64_t* counts) {
    uint32_t const j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n)
        return;
    WindowBeam w;
    counts[j] = b.marked[j] && window_beam(b, *r, first + j, w)
                    ? cut(w.h, {}, kOptixPieceWidths, j, [](beam::Piece const&) {})
                    : 0;
}

// Writes the range [s0, s1) of t of each window piece (the first from -inf, the last to +inf, as
// in the cut of a beam) and the box of its axis, which window_pairs grows by the width of a beam.
__global__ void window_write_kernel(BeamFind b, BeamReach const* r, uint32_t first, uint32_t n,
                                    uint64_t const* offsets, beam::Piece* windows, Box* boxes) {
    uint32_t const j = blockIdx.x * blockDim.x + threadIdx.x;
    WindowBeam w;
    if (j >= n || !b.marked[j] || !window_beam(b, *r, first + j, w))
        return;
    uint64_t k = offsets[j];
    Vec3f const grow(w.pad);
    cut(w.h, {}, kOptixPieceWidths, first + j, [&](beam::Piece const& p) {
        PieceEnds const e = ends(w.h, p);
        Vec3f const lo = (csk::min)(e.a, e.c) - grow, hi = (csk::max)(e.a, e.c) + grow;
        windows[k] = {p.beam, w.t_a + p.s0, w.t_a + p.s1};
        boxes[k++] = {{lo.x, lo.y, lo.z}, {hi.x, hi.y, hi.z}};
    });
}

// The pairs of map piece order[i] (or piece i): tests every window piece whose box, grown by the
// beam's width over the map piece, the axis of the map piece enters.
__global__ void window_pairs_kernel(BeamFind b, uint32_t const* order, uint32_t n, BoxTree tree,
                                    PairSink sink) {
    uint32_t const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    uint32_t const p = order ? order[i] : i;
    beam::GpuPiece const& g = b.pieces[p];
    PieceEnds const e = ends(g.header, g.piece);
    if (!(dot(e.v, e.v) > 0.0f)) // a beam beam::hit refuses for its length
        return;
    beam::PixelFootprint const f{{b.eye[0], b.eye[1], b.eye[2]}, b.angle};
    Vec3f const inv{1.0f / e.v.x, 1.0f / e.v.y, 1.0f / e.v.z},
        w(fmaxf(beam::width(g.header, f, e.a, e.sa), beam::width(g.header, f, e.c, e.sb)));
    walk(
        tree.nodes, tree.root,
        [&](PhotonBox const& box) {
            return slab(g.header.p0, inv, box.lo - w, box.hi + w, e.sa, e.sb);
        },
        [&](uint32_t k) {
            beam::Hit h;
            if (b.hit_window(p, k, h))
                sink.add(b.windows[k].beam, g.piece.beam);
        });
}

// The pairs of query i at a point: tests every piece whose box holds the point.
__global__ void beam_point_pairs_kernel(BeamFind b, QueryArrays qs, BoxTree tree, uint32_t first,
                                        uint32_t n, PairSink sink) {
    uint32_t const j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n)
        return;
    uint32_t const i = first + j;
    Query const q = qs[i];
    walk(
        tree.nodes, tree.root,
        [&](PhotonBox const& box) {
            bool in = true;
            for (int a = 0; a < 3; ++a)
                in = in && box.lo[a] <= q.x[a] && q.x[a] <= box.hi[a];
            return in;
        },
        [&](uint32_t p) {
            beam::PointHit h;
            if (b.hit(p, q, h))
                sink.add(i, b.pieces[p].piece.beam);
        });
}

__global__ void pick_kernel(PhotonMapView<unsigned char> m, uint32_t record_bytes, QueryArrays q,
                            PickArrays a, Energy e, Kernel k, uint32_t first, uint32_t n) {
    uint32_t const j = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t const i = first + j;
    if (j >= n || !a.live(i))
        return;
    Query query = q[i];
    query.u = a.u_at(i);
    auto const record = [&](uint32_t d) { return m.records + std::size_t{d} * record_bytes; };
    auto const energy = [&](uint32_t d) { return e(record(d)); };
    if (a.sees()) {
        float const c = a.credit_at(i);
        a.write(i, pick(m, query, k, energy, AcceptAll{},
                        [&](uint32_t d, float w) { a.see(record(d), c * w); }));
    } else {
        a.write(i, pick(m, query, k, energy));
    }
}

// Whether a pair, read as one 64-bit word with the query in its low half, belongs to an unmarked
// window (drop_marked).
struct Unmarked {
    uint32_t const* marked;
    uint32_t first;
    __device__ bool operator()(unsigned long long pair) const {
        return !marked[static_cast<uint32_t>(pair) - first];
    }
};

template <class P> __global__ void store_kernel(P* to, P p) {
    *to = p;
}

} // namespace

int find_pairs_walk(PhotonMapView<unsigned char> const& m, QueryArrays const& q, uint32_t first,
                    uint32_t const* order, uint32_t n, PairSink const& sink,
                    void* stream) noexcept {
    pairs_kernel<<<blocks(n), kBlock, 0, static_cast<cudaStream_t>(stream)>>>(m, q, first, order, n,
                                                                              sink);
    return cudaPeekAtLastError();
}

int find_ray_pairs_walk(PhotonMapView<unsigned char> const& m, RayArrays const& q, uint32_t first,
                        uint32_t n, PairSink const& sink, void* stream) noexcept {
    ray_pairs_kernel<<<blocks(n), kBlock, 0, static_cast<cudaStream_t>(stream)>>>(m, q, first, n,
                                                                                  sink);
    return cudaPeekAtLastError();
}

int query_boxes(QueryArrays const& q, uint32_t first, uint32_t n, Box* boxes,
                void* stream) noexcept {
    query_boxes_kernel<<<blocks(n), kBlock, 0, static_cast<cudaStream_t>(stream)>>>(q, first, n,
                                                                                    boxes);
    return cudaPeekAtLastError();
}

int find_beam_pairs_walk(BeamFind const& b, BoxTree const& tree, uint32_t first, uint32_t n,
                         PairSink const& sink, void* stream) noexcept {
    beam_pairs_kernel<<<blocks(n), kBlock, 0, static_cast<cudaStream_t>(stream)>>>(b, tree, first,
                                                                                   n, sink);
    return cudaPeekAtLastError();
}

int beam_reach(void const* beams, uint32_t n, beam::PixelFootprint f, BeamReach* r,
               void* stream) noexcept {
    beam_reach_kernel<<<blocks(n), kBlock, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<beam::Header const*>(beams), n, f, r);
    return cudaPeekAtLastError();
}

int window_count(BeamFind const& b, BeamReach const* r, uint32_t first, uint32_t n,
                 uint64_t* counts, void* stream) noexcept {
    window_count_kernel<<<blocks(n), kBlock, 0, static_cast<cudaStream_t>(stream)>>>(b, r, first, n,
                                                                                     counts);
    return cudaPeekAtLastError();
}

int window_write(BeamFind const& b, BeamReach const* r, uint32_t first, uint32_t n,
                 uint64_t const* offsets, beam::Piece* windows, Box* boxes, void* stream) noexcept {
    window_write_kernel<<<blocks(n), kBlock, 0, static_cast<cudaStream_t>(stream)>>>(
        b, r, first, n, offsets, windows, boxes);
    return cudaPeekAtLastError();
}

int find_window_pairs_walk(BeamFind const& b, uint32_t const* order, uint32_t n,
                           BoxTree const& tree, PairSink const& sink, void* stream) noexcept {
    window_pairs_kernel<<<blocks(n), kBlock, 0, static_cast<cudaStream_t>(stream)>>>(b, order, n,
                                                                                     tree, sink);
    return cudaPeekAtLastError();
}

int drop_marked(void* scratch, std::size_t& bytes, uint32_t const* marked, uint32_t first,
                uint32_t* pairs, uint32_t count, uint64_t* kept, void* stream) noexcept {
    return cub::DeviceSelect::If(scratch, bytes, reinterpret_cast<unsigned long long*>(pairs), kept,
                                 static_cast<int>(count), Unmarked{marked, first},
                                 static_cast<cudaStream_t>(stream));
}

int find_beam_point_pairs_walk(BeamFind const& b, QueryArrays const& q, BoxTree const& tree,
                               uint32_t first, uint32_t n, PairSink const& sink,
                               void* stream) noexcept {
    beam_point_pairs_kernel<<<blocks(n), kBlock, 0, static_cast<cudaStream_t>(stream)>>>(
        b, q, tree, first, n, sink);
    return cudaPeekAtLastError();
}

int pick_walk(PhotonMapView<unsigned char> const& m, uint32_t record_bytes, QueryArrays const& q,
              PickArrays const& a, Energy const& e, Kernel k, uint32_t first, uint32_t n,
              void* stream) noexcept {
    pick_kernel<<<blocks(n), kBlock, 0, static_cast<cudaStream_t>(stream)>>>(m, record_bytes, q, a,
                                                                             e, k, first, n);
    return cudaPeekAtLastError();
}

template <class P> int store_params(P* to, P const& p, void* stream) noexcept {
    store_kernel<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(to, p);
    return cudaPeekAtLastError();
}
template int store_params(PairParams*, PairParams const&, void*) noexcept;
template int store_params(PickParams*, PickParams const&, void*) noexcept;

} // namespace detail
CSK_NAMESPACE_END
