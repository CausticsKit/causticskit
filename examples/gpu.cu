// Tier 1 on the GPU, with no photon on the host. The host's kernel stores its photons in the
// store's slots, the store appends them, the map is built on the device, and the host's kernel
// gathers each pixel through the map's kd walk.
#include <causticskit/causticskit.hpp>

#include <cstdio>
#include <cuda_runtime.h>
#include <vector>

#include "scene.h"

__global__ void trace(scene::Scene s, csk::PhotonSlots<csk::RgbPhoton> slots) {
    uint32_t const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < slots.n)
        s.emit(0, i, slots.n, [&](csk::Vec3f x, csk::Vec3f wi, csk::Vec3f flux) {
            slots.store(i, {x}, {wi, flux});
        });
}

__global__ void lookup(scene::Scene s, csk::PhotonMapView<csk::RgbPhoton> view, csk::Vec3f* img) {
    uint32_t const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= scene::kPixels)
        return;
    csk::Vec3f L{};
    csk::gather(view, csk::Query{s.pixel(i)}, csk::Kernel::Cone, [&](uint32_t j, float w) {
        L = L + view[j].flux * (w * s.albedo / csk::pi<float>);
    });
    img[i] = L;
}

int main() {
    scene::Scene const s{};
    uint32_t const n = 1u << 18;
    csk::Device const gpu{csk::GpuDeviceDesc()}; // CUDA device 0: its primary context and the
                                                 // legacy stream, which the launches share
    if (!gpu)
        return scene::fail(csk::Device());
    csk::DepositsDesc dd;
    dd.slots = n; // one a photon
    csk::PhotonDeposits<csk::RgbPhoton> photons(gpu, dd);
    csk::PhotonMapDesc md;
    md.gpu.accel = CSK_GPU_ACCEL_NONE; // for the kd walk; needs no OptiX
    csk::PhotonMap map(gpu, md);

    trace<<<(n + 255) / 256, 256>>>(s, photons.slots());
    if (!photons.compact(n) || !map.build(photons, csk::Radius::knn()))
        return scene::fail(gpu);

    std::vector<csk::Vec3f> out(scene::kPixels);
    csk::Vec3f* img = nullptr;
    if (cudaMalloc(&img, out.size() * sizeof(csk::Vec3f)) != cudaSuccess)
        return 1;
    lookup<<<(scene::kPixels + 255) / 256, 256>>>(s, map.view<csk::RgbPhoton>(), img);
    cudaMemcpy(out.data(), img, out.size() * sizeof(csk::Vec3f), cudaMemcpyDeviceToHost);
    cudaFree(img);
    std::printf("%u photons stored: gpu.pfm\n", map.size());
    return cudaGetLastError() == cudaSuccess && map.size() > 0 && scene::write_pfm("gpu.pfm", out)
               ? 0
               : 1;
}
