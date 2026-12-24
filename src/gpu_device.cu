#include <cfloat>
#include <cub/device/device_scan.cuh>
#include <cuda_runtime_api.h>

#include "beam_cut.h"
#include "gpu_kernels.h"

CSK_NAMESPACE_BEGIN
namespace detail {
namespace {

__global__ void photon_boxes_kernel(PhotonHeader const* headers, uint32_t n, Box* boxes) {
    uint32_t const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    PhotonHeader const p = headers[i];
    // Grown by the rounding slack of walk_ray (photon.h) for t up to 2^14 r, so that a ray whose
    // float test accepts the photon also hits the box.
    float const e = p.radius + (p.radius + 0x1p14f * p.radius) * 0x1p-21f;
    Box b;
    for (int a = 0; a < 3; ++a) {
        float const l = p.pos[a] - e, h = p.pos[a] + e;
        b.lo[a] = fmaxf(l - fabsf(l) * 0x1p-23f, -FLT_MAX);
        b.hi[a] = fminf(h + fabsf(h) * 0x1p-23f, FLT_MAX);
    }
    boxes[i] = b;
}

__global__ void cut_count_kernel(beam::Header const* beams, uint32_t n, beam::PixelFootprint f,
                                 float k, uint64_t* counts) {
    uint32_t const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        counts[i] = cut(beams[i], f, k, i, [](beam::Piece const&) {});
}

__global__ void cut_write_kernel(beam::Header const* beams, uint32_t n, beam::PixelFootprint f,
                                 float k, uint64_t const* first, beam::GpuPiece* pieces,
                                 Box* boxes) {
    uint32_t const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    beam::Header const b = beams[i];
    uint64_t j = first[i];
    float const pad = cut_pad(b, f);
    cut(b, f, k, i, [&](beam::Piece const& p) {
        Bounds3f const x = bounds(b, f, p, pad);
        pieces[j] = {b, p};
        boxes[j++] = {{x.lo.x, x.lo.y, x.lo.z}, {x.hi.x, x.hi.y, x.hi.z}};
    });
}

__global__ void cut_instances_kernel(beam::Header const* beams, uint32_t n, beam::PixelFootprint f,
                                     float k, uint64_t const* first, beam::GpuPiece* pieces,
                                     Instance proto, Instance* instances) {
    uint32_t const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    beam::Header const b = beams[i];
    uint64_t j = first[i];
    float const pad = cut_pad(b, f);
    cut(b, f, k, i, [&](beam::Piece const& p) {
        Instance x = proto;
        if (!obb(b, f, p, pad, x.transform))
            x.mask = 0;
        pieces[j] = {b, p};
        instances[j++] = x;
    });
}

__global__ void beam_check_kernel(beam::Header* beams, uint32_t n, beam::PixelFootprint f,
                                  PhotonTime const* times, uint32_t* found) {
    uint32_t const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    beams[i].csk_reserved = 0;
    // The same test as cskBeamMapBuild (beam_map.cpp), and a finite time as in check_deposits.
    if (!valid_beam(beams[i], f))
        found[0] = 1;
    if (!times)
        return;
    PhotonTime const t = times[i];
    if (!is_finite(t.t) || !is_finite(t.h))
        found[0] = 1;
}

__global__ void check_deposits_kernel(PhotonHeader const* headers, uint32_t n, float radius,
                                      PhotonTime const* times, PhotonHeader* to, uint32_t* found) {
    uint32_t const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    PhotonHeader p = headers[i];
    if (radius >= 0.0f)
        p.radius = radius;
    for (uint16_t& x : p.csk_reserved)
        x = 0;
    if (to)
        to[i] = p;
    // The Deposited test of the CPU build (photon_map.cpp), plus a finite position and time,
    // which a CPU pass drops (pass.h). OptiX documents no behaviour for a non-finite box.
    PhotonTime const t = times ? times[i] : PhotonTime{};
    if (!(p.radius >= 0.0f) || !finite(p.pos) || !is_finite(t.t) || !is_finite(t.h))
        found[0] = 1;
    if (t.h < 1.0f)
        atomicAdd(&found[1], 1u);
}

} // namespace

int cuda_device_count(int& n) noexcept {
    return cudaGetDeviceCount(&n);
}

int photon_boxes(void const* headers, uint32_t n, Box* boxes, void* stream) noexcept {
    photon_boxes_kernel<<<blocks(n), kBlock, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<PhotonHeader const*>(headers), n, boxes);
    return cudaPeekAtLastError();
}

int cut_count(void const* beams, uint32_t n, beam::PixelFootprint f, float k, uint64_t* counts,
              void* stream) noexcept {
    cut_count_kernel<<<blocks(n), kBlock, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<beam::Header const*>(beams), n, f, k, counts);
    return cudaPeekAtLastError();
}

int piece_offsets(void* scratch, std::size_t& bytes, uint64_t const* counts, uint64_t* first,
                  uint32_t n, void* stream) noexcept {
    return cub::DeviceScan::ExclusiveSum(scratch, bytes, counts, first, static_cast<int>(n),
                                         static_cast<cudaStream_t>(stream));
}

int cut_write(void const* beams, uint32_t n, beam::PixelFootprint f, float k, uint64_t const* first,
              beam::GpuPiece* pieces, Box* boxes, void* stream) noexcept {
    cut_write_kernel<<<blocks(n), kBlock, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<beam::Header const*>(beams), n, f, k, first, pieces, boxes);
    return cudaPeekAtLastError();
}

int cut_instances(void const* beams, uint32_t n, beam::PixelFootprint f, float k,
                  uint64_t const* first, beam::GpuPiece* pieces, Instance const& proto,
                  Instance* instances, void* stream) noexcept {
    cut_instances_kernel<<<blocks(n), kBlock, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<beam::Header const*>(beams), n, f, k, first, pieces, proto, instances);
    return cudaPeekAtLastError();
}

int beam_check(void* beams, uint32_t n, beam::PixelFootprint f, void const* times, uint32_t* found,
               void* stream) noexcept {
    beam_check_kernel<<<blocks(n), kBlock, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<beam::Header*>(beams), n, f, static_cast<PhotonTime const*>(times), found);
    return cudaPeekAtLastError();
}

int check_deposits(void const* headers, uint32_t n, float radius, void const* times, void* to,
                   uint32_t* found, void* stream) noexcept {
    check_deposits_kernel<<<blocks(n), kBlock, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<PhotonHeader const*>(headers), n, radius, static_cast<PhotonTime const*>(times),
        static_cast<PhotonHeader*>(to), found);
    return cudaPeekAtLastError();
}

} // namespace detail
CSK_NAMESPACE_END
