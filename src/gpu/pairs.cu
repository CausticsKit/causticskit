// cskGpuPhotonMapFindPairs and cskGpuPhotonMapPick under NONE, each query's csk::gather or
// csk::pick in a plain kernel; and the store of the library's OptiX launch params.
#include <cuda_runtime_api.h>

#include "pairs_module.h"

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

int pick_kd(PhotonMapView<unsigned char> const& m, uint32_t record_bytes, QueryArrays const& q,
            PickArrays const& a, Energy const& e, Kernel k, uint32_t first, uint32_t n,
            void* stream) noexcept {
    pick_kernel<<<blocks(n), kBlock, 0, static_cast<cudaStream_t>(stream)>>>(m, record_bytes, q, a,
                                                                             e, k, first, n);
    return cudaPeekAtLastError();
}

int store_params(PairParams* to, PairParams const& p, void* stream) noexcept {
    store_kernel<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(to, p);
    return cudaPeekAtLastError();
}
int store_params(PickParams* to, PickParams const& p, void* stream) noexcept {
    store_kernel<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(to, p);
    return cudaPeekAtLastError();
}

} // namespace detail
CSK_NAMESPACE_END
