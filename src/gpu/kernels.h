// What the runtime's CUDA sources define, for its C++ sources. A .cu includes this, CUDA's and
// the library's public headers, never the runtime's host headers: ../device.h brings TBB, whose
// <immintrin.h> CUDA 12.0's nvcc cannot parse under GCC 12 (__builtin_ia32_ldtilecfg in
// amxtileintrin.h).
#pragma once

#include <causticskit/beam.h>
#include <causticskit/photon.h>

#include <cstddef>
#include <cstdint>

CSK_NAMESPACE_BEGIN
namespace detail {

// cudaGetDeviceCount's result (a cudaError_t). A failed initialization (no device or driver,
// or ASan's protected shadow gap) cannot be consumed: every later CUDA call returns it.
int cuda_device_count(int& n) noexcept;

// An OptixAabb.
struct Box {
    float lo[3], hi[3];
};

// Queues the boxes of n > 0 deposits' balls (PhotonNodes) on `stream` (a cudaStream_t): pos -+
// radius, as mr-sanders' (path_pool.cpp:682-684), clamped to -+FLT_MAX where it overflows, as an
// infinite radius's does (plan-m3 graft 10: OptiX documents no infinite box); `boxes` may be
// `nodes`, each box over its node. The launch's cudaError_t.
int photon_boxes(void const* nodes, uint32_t n, Box* boxes, void* stream) noexcept;
// The same for n > 0 beams (beam::Headers): beam::bounds, the box mr-sanders gives OptiX
// (path_pool.cpp:914), unclamped: cskBeamMapBuild refuses a box past 1.844e18.
int beam_boxes(void const* beams, uint32_t n, Box* boxes, void* stream) noexcept;
// Queues a device build's radii for n > 0 deposits' PhotonNodes on `stream`: `radius` for each
// (Global's) or, if it is negative, each one's own (Deposited's), and their reserved fields
// zeroed; *refused = 1 where a radius is NaN or negative or a position is not finite. The
// launch's cudaError_t.
int deposit_radii(void* nodes, uint32_t n, float radius, uint32_t* refused, void* stream) noexcept;

// Queues the Knn radius stage (knn.h) over n > 0 nodes in kd order on `stream`: radii[i] is
// node i's, of its N <= kKnnHeap nearest, itself counted. The launch's cudaError_t.
int knn_radii(void const* nodes, uint32_t n, uint32_t N, float cap2, float* radii,
              void* stream) noexcept;

// A GPU deposits' slots or store (deposits.cu): nodes, records of record_bytes, times if timed,
// and the slots' flags.
struct DepositArrays {
    PhotonNode* nodes = nullptr;
    unsigned char* records = nullptr;
    PhotonTime* times = nullptr;
    uint8_t* stored = nullptr;
};

// select_deposits' scratch for n slots, from CUB (a cudaError_t).
int select_deposits_bytes(uint32_t n, std::size_t& bytes) noexcept;
// Queues on `stream` the indices of the slots of [0, n > 0) that are stored and finite into
// index, in slot order, and their number into *kept (a cudaError_t).
int select_deposits(DepositArrays const& slots, uint32_t n, void* scratch, std::size_t bytes,
                    uint32_t* index, uint32_t* kept, void* stream) noexcept;
// Queues the copy of the slots index[0, n > 0) to the store's [at, at + n).
int gather_deposits(DepositArrays const& slots, uint32_t const* index, uint32_t n,
                    DepositArrays const& store, uint32_t at, uint32_t record_bytes,
                    void* stream) noexcept;

} // namespace detail
CSK_NAMESPACE_END
