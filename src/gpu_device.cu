#include <cfloat>
#include <cub/device/device_scan.cuh>
#include <cuda_runtime_api.h>

#include "beam_cut.h"
#include "gpu_kernels.h"

CSK_NAMESPACE_BEGIN
namespace detail {
namespace {

__global__ void photon_boxes_kernel(PhotonNode const* nodes, uint32_t n, Box* boxes) {
    uint32_t const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    PhotonNode const p = nodes[i];
    Box b;
    for (int a = 0; a < 3; ++a) {
        b.lo[a] = fmaxf(p.pos[a] - p.radius, -FLT_MAX);
        b.hi[a] = fminf(p.pos[a] + p.radius, FLT_MAX);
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

__global__ void beam_check_kernel(beam::Header* beams, uint32_t n, beam::PixelFootprint f,
                                  PhotonTime const* times, uint32_t* found) {
    uint32_t const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    beams[i].csk_reserved = 0;
    // cskBeamMapBuild's test (beam_map.cpp), and a finite time as deposit_radii's
    if (!valid_beam(beams[i], f))
        found[0] = 1;
    if (!times)
        return;
    PhotonTime const t = times[i];
    if (!is_finite(t.t) || !is_finite(t.h))
        found[0] = 1;
    if (t.h < 1.0f)
        atomicAdd(&found[1], 1u);
}

__global__ void beam_nodes_kernel(beam::Header const* beams, uint32_t n, PhotonNode* nodes) {
    uint32_t const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    PhotonNode p{};
    p.pos = 0.5f * (beams[i].p0 + beams[i].p1);
    nodes[i] = p;
}

__global__ void box_nodes_kernel(Box const* boxes, uint32_t n, PhotonNode* nodes) {
    uint32_t const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    PhotonNode p{};
    for (int c = 0; c < 3; ++c)
        p.pos[c] = 0.5f * (boxes[i].lo[c] + boxes[i].hi[c]);
    nodes[i] = p;
}

__global__ void deposit_radii_kernel(PhotonNode* nodes, uint32_t n, float radius,
                                     PhotonTime const* times, uint32_t* found) {
    uint32_t const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    PhotonNode p = nodes[i];
    if (radius >= 0.0f)
        p.radius = radius;
    p.csk_reach = 0.0f;
    p.csk_axis = 0;
    nodes[i] = p;
    // The CPU build's Deposited test (photon_map.cpp), and a finite box: OptiX documents none
    // for a non-finite one. A pass drops a non-finite time (pass.h).
    PhotonTime const t = times ? times[i] : PhotonTime{};
    if (!(p.radius >= 0.0f) || !is_finite(p.pos.x) || !is_finite(p.pos.y) || !is_finite(p.pos.z) ||
        !is_finite(t.t) || !is_finite(t.h))
        found[0] = 1;
    if (t.h < 1.0f)
        atomicAdd(&found[1], 1u);
}

} // namespace

int cuda_device_count(int& n) noexcept {
    return cudaGetDeviceCount(&n);
}

int photon_boxes(void const* nodes, uint32_t n, Box* boxes, void* stream) noexcept {
    photon_boxes_kernel<<<blocks(n), kBlock, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<PhotonNode const*>(nodes), n, boxes);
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

int beam_check(void* beams, uint32_t n, beam::PixelFootprint f, void const* times, uint32_t* found,
               void* stream) noexcept {
    beam_check_kernel<<<blocks(n), kBlock, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<beam::Header*>(beams), n, f, static_cast<PhotonTime const*>(times), found);
    return cudaPeekAtLastError();
}

int beam_nodes(void const* beams, uint32_t n, void* nodes, void* stream) noexcept {
    beam_nodes_kernel<<<blocks(n), kBlock, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<beam::Header const*>(beams), n, static_cast<PhotonNode*>(nodes));
    return cudaPeekAtLastError();
}

int box_nodes(Box const* boxes, uint32_t n, void* nodes, void* stream) noexcept {
    box_nodes_kernel<<<blocks(n), kBlock, 0, static_cast<cudaStream_t>(stream)>>>(
        boxes, n, static_cast<PhotonNode*>(nodes));
    return cudaPeekAtLastError();
}

int deposit_radii(void* nodes, uint32_t n, float radius, void const* times, uint32_t* found,
                  void* stream) noexcept {
    deposit_radii_kernel<<<blocks(n), kBlock, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<PhotonNode*>(nodes), n, radius, static_cast<PhotonTime const*>(times), found);
    return cudaPeekAtLastError();
}

} // namespace detail
CSK_NAMESPACE_END
