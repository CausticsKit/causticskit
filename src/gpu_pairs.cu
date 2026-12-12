// cskPhotonMapFindPairs, cskBeamMapFindPairs and cskPhotonMapPick under NONE, each
// query's csk::gather, walk of the pieces' tree or csk::pick in a plain kernel; a PerQuery find's
// query boxes; and the store of the library's OptiX launch params.
#include <cfloat>
#include <cuda_runtime_api.h>

#include "beam_widths.h"
#include "gpu_pairs_module.h"

CSK_NAMESPACE_BEGIN
namespace detail {
namespace {

__global__ void pairs_kernel(PhotonMapView<unsigned char> m, QueryArrays q, uint32_t first,
                             uint32_t n, PairSink sink) {
    uint32_t const j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n)
        return;
    uint32_t const i = first + j;
    gather(m, q[i], Kernel::Uniform, [&](uint32_t d, float) { sink.add(i, d); });
}

__global__ void query_boxes_kernel(QueryArrays q, uint32_t first, uint32_t n, Box* boxes) {
    uint32_t const j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n)
        return;
    Query const query = q[first + j];
    bool const ok = query.r > 0.0f && is_finite(query.r) && is_finite(query.x.x) &&
                    is_finite(query.x.y) && is_finite(query.x.z);
    float const r = ok ? query.r : 0.0f;
    Box b;
    for (int a = 0; a < 3; ++a) {
        float const x = ok ? query.x[a] : 0.0f;
        b.lo[a] = fmaxf(x - r, -FLT_MAX);
        b.hi[a] = fminf(x + r, FLT_MAX);
    }
    boxes[j] = b;
}

// Query i's pairs: every piece whose box its window enters, tested as the OptiX module's
// intersection program tests one.
__global__ void beam_pairs_kernel(BeamFind b, Bounds3f const* tree, uint32_t n_pieces,
                                  uint32_t first, uint32_t n, PairSink sink) {
    uint32_t const j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n)
        return;
    uint32_t const i = first + j;
    beam::Query const q = b.query(i);
    float const t_max = fminf(q.t_far, FLT_MAX);
    if (!beam::valid(q) || !(q.t_near <= t_max))
        return;
    Vec3f const inv{1.0f / q.dir.x, 1.0f / q.dir.y, 1.0f / q.dir.z};
    range_walk(
        tree, n_pieces,
        [&](Bounds3f const& box) {
            return slab(q.origin, inv, box.lo, box.hi, q.t_near, t_max) ? 0.0f : INFINITY;
        },
        [] { return INFINITY; },
        [&](uint32_t p) {
            beam::Hit h;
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

template <class P> __global__ void store_kernel(P* to, P p) {
    *to = p;
}

} // namespace

int find_pairs_kd(PhotonMapView<unsigned char> const& m, QueryArrays const& q, uint32_t first,
                  uint32_t n, PairSink const& sink, void* stream) noexcept {
    pairs_kernel<<<blocks(n), kBlock, 0, static_cast<cudaStream_t>(stream)>>>(m, q, first, n, sink);
    return cudaPeekAtLastError();
}

int query_boxes(QueryArrays const& q, uint32_t first, uint32_t n, Box* boxes,
                void* stream) noexcept {
    query_boxes_kernel<<<blocks(n), kBlock, 0, static_cast<cudaStream_t>(stream)>>>(q, first, n,
                                                                                    boxes);
    return cudaPeekAtLastError();
}

int find_beam_pairs_kd(BeamFind const& b, Bounds3f const* tree, uint32_t n_pieces, uint32_t first,
                       uint32_t n, PairSink const& sink, void* stream) noexcept {
    beam_pairs_kernel<<<blocks(n), kBlock, 0, static_cast<cudaStream_t>(stream)>>>(
        b, tree, n_pieces, first, n, sink);
    return cudaPeekAtLastError();
}

int pick_kd(PhotonMapView<unsigned char> const& m, uint32_t record_bytes, QueryArrays const& q,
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
