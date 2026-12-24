// Kernel for test_gpu_maps.cpp: csk::ray_visit of each pair of a ray find, one pair per thread,
// as a host's kernel would weigh them.
#include "gpu_lookup.h"

namespace {

template <class M>
__global__ void ray_visits_kernel(M m, csk::RayQuery const* q, csk::PairsView p, csk::Kernel k,
                                  csk::RayVisit* out) {
    uint32_t const j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < p.count)
        out[j] = csk::ray_visit(m, p.deposit(j), q[p.query(j)], k);
}

template <class M>
void queue(M const& m, csk::RayQuery const* rays, csk::PairsView const& p, csk::Kernel k,
           csk::RayVisit* out, void* stream) {
    if (p.count)
        ray_visits_kernel<<<(p.count + 127) / 128, 128, 0, static_cast<cudaStream_t>(stream)>>>(
            m, rays, p, k, out);
}

} // namespace

void queue_ray_visits(csk::PhotonMapView<csk::RgbPhoton> const& m, csk::RayQuery const* rays,
                      csk::PairsView const& p, csk::Kernel k, csk::RayVisit* out, void* stream) {
    queue(m, rays, p, k, out, stream);
}

void queue_ray_visits(csk::optix::Photons<csk::RgbPhoton> const& m, csk::RayQuery const* rays,
                      csk::PairsView const& p, csk::Kernel k, csk::RayVisit* out, void* stream) {
    queue(m, rays, p, k, out, stream);
}
